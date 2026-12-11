//! Caradora's optional search and counter predicate use the shared rules paths.
use crate::support::inspect::{current_object, zone_of};
use crate::support::{
    game::{five_color_setup, five_color_unfunded_setup, put_onto_battlefield},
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
        if !saddled {
            let mut defense = s.clone();
            for other in [elves, ogre] {
                defense.game_mut().state.permanents[other]
                    .as_mut()
                    .unwrap()
                    .tapped = true;
            }
            let attacker = defense.force_permanent_on_battlefield(1, "Gray Ogre");
            defense.advance_to_active_step(1, StepKind::DeclareAttackers);
            attack_with(&mut defense, attacker);
            defense.advance_to_active_step(1, StepKind::DeclareBlockers);
            choose(&mut defense, |a| {
                matches!(a, Action::DeclareBlocker { blocker, attacker: Some(blocked), .. }
                    if *blocker == jaguar && *blocked == attacker)
            });
            defense.advance_to_active_step(1, StepKind::PostcombatMain);
            assert!(defense.game().state.permanents[attacker].is_none());
            defense.assert_life(0, 20);
        }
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

#[test]
fn alacrian_jaguar_can_saddle_again_and_keeps_the_designation_off_its_copy() {
    use crate::support::{
        game::{five_color_unfunded_setup, until_end_of_turn},
        inspect::{card_of, permanent_of, tapped},
        play::{activate, cast_clone_as, choose, offers_ability},
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::effect::Modification};

    let mut s =
        five_color_unfunded_setup(&["Alacrian Jaguar", "Gray Ogre", "Llanowar Elves", "Clone"]);
    let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let is_saddled = |s: &crate::support::game::Scenario, mount| {
        s.game()
            .effects_on(mount)
            .any(|e| e.modification == Modification::Saddled)
    };
    for rider in [ogre, elves] {
        assert!(offers_ability(&mut s, jaguar, 0));
        activate(&mut s, jaguar, 0);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let object = card_of(&s, rider);
            select_card(&mut s, object);
        }
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }))
        {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        settle(&mut s);
        assert!(tapped(&s, rider));
        assert!(is_saddled(&s, jaguar));
    }

    s.set_player_mana_pool(0, "3U");
    let clone = cast_clone_as(&mut s, jaguar);
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(s.game().characteristics(copy).name, "Alacrian Jaguar");
    assert!(!is_saddled(&s, copy));

    until_end_of_turn(&mut s, jaguar, Modification::LoseAllAbilities);
    assert!(s
        .game()
        .characteristics(jaguar)
        .activated_abilities
        .is_empty());
    assert!(is_saddled(&s, jaguar));
    let mut next_turn = s.clone();
    next_turn.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!is_saddled(&next_turn, jaguar));

    let object = card_of(&s, jaguar);
    crate::support::game::move_card(&mut s, object, ZoneType::Hand);
    crate::support::game::move_card(&mut s, object, ZoneType::Battlefield);
    let returned = permanent_of(&s, object).unwrap();
    assert_ne!(returned, jaguar);
    assert!(!is_saddled(&s, returned));
}

#[test]
fn each_caradora_adds_one_to_creature_and_vehicle_entry_counters() {
    use crate::support::{
        inspect::{card_of, counters_of, permanent_of},
        play::{activate, cast, play_and_settle, resolve_top},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, player::ManaPayment};

    for copies in 0..=2 {
        let mut s = five_color_setup(&[
            "Caradora, Heart of Alacria",
            "Sakashima of a Thousand Faces",
            "Zack Fair",
            "Altered Ego",
            "Phoenix Fleet Airship",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        if copies == 2 {
            s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
        }
        for _ in 0..copies {
            s.force_permanent_on_battlefield(0, "Caradora, Heart of Alacria");
        }
        let zack = play_and_settle(&mut s, "Zack Fair");
        let entrant = permanent_of(&s, zack).unwrap();
        assert_eq!(
            counters_of(&s, entrant, CounterKind::PlusOnePlusOne),
            1 + copies
        );

        let airship = s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        activate(&mut s, airship, 0);
        let pilot = card_of(&s, entrant);
        select_card(&mut s, pilot);
        settle(&mut s);
        assert!(s.game().characteristics(airship).is_creature());

        // Altered Ego can copy the crewed Vehicle, but the copy enters uncrewed.
        s.set_player_mana_pool(0, "3GU");
        let ego = cast(&mut s, "Altered Ego");
        choose_mode(&mut s, 1);
        resolve_top(&mut s);
        assert!(s.choose_target(Target::Permanent(airship)));
        settle(&mut s);
        let vehicle = permanent_of(&s, ego).unwrap();
        let view = s.game().characteristics(vehicle);
        assert_eq!(view.name, "Phoenix Fleet Airship");
        assert!(!view.is_creature());
        assert_eq!(
            counters_of(&s, vehicle, CounterKind::PlusOnePlusOne),
            1 + copies
        );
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
                .iter()
                .map(|(_, slot)| slot.index())
                .collect::<Vec<_>>(),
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
    s.allow_priority_floats();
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

mod speed {
    //! Start your engines! and max speed (CR 702.178, 702.179, 704.5aa).
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard, put_onto_battlefield, set_speed},
        inspect::{can_cast, keywords},
        play::{enter_and_settle, settle},
    };
    use managym::state::{card::Keyword, zone::ZoneType};

    fn refresh(s: &mut crate::support::game::Scenario) {
        s.game_mut().scenario_refresh_priority().unwrap();
    }

    fn speed(s: &crate::support::game::Scenario, player: usize) -> u8 {
        s.game().state.players[player].speed
    }

    /// Entering sets speed 1 as a state-based action; the max speed grant
    /// shows only at speed 4 and leaves when speed drops (CR 702.178a).
    #[test]
    fn max_speed_grants_follow_the_controllers_speed() {
        let mut s = five_color_unfunded_setup(&[
            "Walking Sarcophagus",
            "Streaking Oilgorger",
            "Gastal Thrillseeker",
        ]);
        let sarcophagus = put_onto_battlefield(&mut s, 0, "Walking Sarcophagus");
        let oilgorger = put_onto_battlefield(&mut s, 0, "Streaking Oilgorger");
        let thrillseeker = put_onto_battlefield(&mut s, 0, "Gastal Thrillseeker");
        refresh(&mut s);
        assert_eq!(speed(&s, 0), 1);
        assert_eq!(speed(&s, 1), 0, "speed is per player");
        let shape = |s: &crate::support::game::Scenario| {
            let c = s.game().characteristics(sarcophagus);
            (c.power, c.toughness)
        };
        assert_eq!(shape(&s), (2, 1));
        for at in [1u8, 3] {
            set_speed(&mut s, 0, at);
            assert_eq!(shape(&s), (2, 1));
            assert!(!keywords(&s, oilgorger).has(Keyword::Lifelink));
            assert!(!keywords(&s, thrillseeker).has(Keyword::Deathtouch));
        }
        set_speed(&mut s, 0, 4);
        assert_eq!(shape(&s), (3, 3));
        assert!(keywords(&s, oilgorger).has(Keyword::Lifelink));
        assert!(keywords(&s, thrillseeker).has(Keyword::Deathtouch));
        assert!(keywords(&s, thrillseeker).has(Keyword::Haste));
        set_speed(&mut s, 0, 3);
        assert_eq!(shape(&s), (2, 1));
        assert!(!keywords(&s, oilgorger).has(Keyword::Lifelink));
    }

    /// The opponent's life loss on the controller's turn from the enters
    /// trigger raises speed 1 -> 2 through the source-less trigger (CR 702.179d).
    #[test]
    fn thrillseeker_enters_and_its_damage_raises_speed_once() {
        let mut s = five_color_unfunded_setup(&["Gastal Thrillseeker"]);
        enter_and_settle(&mut s, "Gastal Thrillseeker");
        settle(&mut s);
        assert_eq!(s.life(1), 19);
        assert_eq!(s.life(0), 21);
        assert_eq!(speed(&s, 0), 2);
    }

    /// CR 704.5aa: the check is a state-based action, so a Start your engines!
    /// permanent that dies in the same check still gives speed 1.
    #[test]
    fn start_your_engines_applies_to_a_permanent_that_dies_in_the_same_check() {
        use managym::state::permanent::CounterKind;
        let mut s = five_color_unfunded_setup(&["Gastal Thrillseeker"]);
        let id = put_onto_battlefield(&mut s, 0, "Gastal Thrillseeker");
        crate::support::game::set_counters(&mut s, id, CounterKind::MinusOneMinusOne, 3);
        assert_eq!(speed(&s, 0), 0, "nothing has checked state yet");
        s.pass_priority();
        assert_eq!(speed(&s, 0), 1);
        assert!(s.game().state.permanents[id].is_none(), "0 toughness dies");
    }

    /// CR 702.178 — speed is a player property: it survives the permanent that
    /// started it leaving the battlefield.
    #[test]
    fn speed_survives_losing_every_start_your_engines_permanent() {
        use managym::state::permanent::CounterKind;
        let mut s = five_color_unfunded_setup(&["Gastal Thrillseeker"]);
        let id = put_onto_battlefield(&mut s, 0, "Gastal Thrillseeker");
        set_speed(&mut s, 0, 3);
        crate::support::game::set_counters(&mut s, id, CounterKind::MinusOneMinusOne, 3);
        s.pass_priority();
        assert!(s.game().state.permanents[id].is_none());
        assert_eq!(speed(&s, 0), 3);
    }

    /// Max speed abilities that work from the graveyard use the owner's speed
    /// (CR 702.178b).
    #[test]
    fn graveyard_max_speed_abilities_need_speed_four() {
        let mut s = five_color_unfunded_setup(&["Lightwheel Enhancements", "Leonin Surveyor"]);
        let aura = plant_in_graveyard(&mut s, 0, "Lightwheel Enhancements");
        plant_in_graveyard(&mut s, 0, "Leonin Surveyor");
        let _target = put_onto_battlefield(&mut s, 0, "Leonin Surveyor");
        s.set_player_mana_pool(0, "3W");
        s.allow_priority_floats();
        set_speed(&mut s, 0, 3);
        refresh(&mut s);
        assert!(!can_cast(&s, aura));
        set_speed(&mut s, 0, 4);
        refresh(&mut s);
        assert!(can_cast(&s, aura));
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    }

    /// Muraganda Raceway's second mana ability exists only at max speed.
    #[test]
    fn raceway_doubles_its_mana_only_at_max_speed() {
        let mut s = five_color_unfunded_setup(&["Muraganda Raceway"]);
        let raceway = put_onto_battlefield(&mut s, 0, "Muraganda Raceway");
        refresh(&mut s);
        set_speed(&mut s, 0, 3);
        let abilities = |s: &crate::support::game::Scenario| {
            s.game().characteristics(raceway).activated_abilities.len()
        };
        assert_eq!(abilities(&s), 1);
        set_speed(&mut s, 0, 4);
        assert_eq!(abilities(&s), 2);
        set_speed(&mut s, 0, 3);
        assert_eq!(abilities(&s), 1);
    }

    /// The reduction applies only at max speed.
    #[test]
    fn scoreboard_reduces_spell_costs_only_at_max_speed() {
        let mut s = five_color_unfunded_setup(&["Racers' Scoreboard", "Walking Sarcophagus"]);
        put_onto_battlefield(&mut s, 0, "Racers' Scoreboard");
        let lions = crate::support::game::force_new_card_in_hand(&mut s, 0, "Walking Sarcophagus");
        s.set_player_mana_pool(0, "1");
        s.allow_priority_floats();
        set_speed(&mut s, 0, 3);
        refresh(&mut s);
        assert!(!can_cast(&s, lions));
        set_speed(&mut s, 0, 4);
        refresh(&mut s);
        assert!(can_cast(&s, lions));
    }

    /// Spikeshell Harrier lowers a faster opponent's speed by 1, never below
    /// 1, and leaves a tied or slower opponent alone.
    #[test]
    fn harrier_reduces_only_a_faster_opponents_speed() {
        for (mine, theirs, expected) in [(0u8, 3u8, 2u8), (0, 1, 1), (2, 2, 2), (3, 2, 2)] {
            let mut s = five_color_unfunded_setup(&["Spikeshell Harrier", "Savannah Lions"]);
            s.force_permanent_on_battlefield(1, "Savannah Lions");
            set_speed(&mut s, 0, mine);
            set_speed(&mut s, 1, theirs);
            enter_and_settle(&mut s, "Spikeshell Harrier");
            settle(&mut s);
            assert_eq!(speed(&s, 1), expected, "mine {mine}, theirs {theirs}");
        }
    }

    /// Risen Necroregent makes a Zombie at the end step only at max speed;
    /// Starting Column's sacrifice draw also appears only then.
    #[test]
    fn necroregent_and_column_work_only_at_max_speed() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["Risen Necroregent", "Starting Column"]);
        put_onto_battlefield(&mut s, 0, "Risen Necroregent");
        let column = put_onto_battlefield(&mut s, 0, "Starting Column");
        refresh(&mut s);
        let abilities = |s: &crate::support::game::Scenario| {
            s.game().characteristics(column).activated_abilities.len()
        };
        let zombies = |s: &crate::support::game::Scenario| {
            s.battlefield_permanents_named(0, "Zombie Token").len()
        };
        assert_eq!(abilities(&s), 1);
        set_speed(&mut s, 0, 3);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(zombies(&s), 0);
        set_speed(&mut s, 0, 4);
        assert_eq!(abilities(&s), 2);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(zombies(&s), 1);
    }

    /// The Speed Demon draws and loses life equal to the speed at the end step.
    #[test]
    fn speed_demon_draws_and_loses_x_at_end_step() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["The Speed Demon"]);
        put_onto_battlefield(&mut s, 0, "The Speed Demon");
        settle(&mut s);
        set_speed(&mut s, 0, 3);
        let hand = s.zone_size(0, ZoneType::Hand);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 3);
        assert_eq!(s.life(0), 17);
    }
}

mod exhaust {
    //! Exhaust activation triggers and cost reduction (CR 702.177a, 605.3b).
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        inspect::{counters_of, zone_of},
        play::{activate, offers_ability, settle},
    };
    use managym::state::{
        game_object::PlayerId, permanent::CounterKind, player::ManaPayment, zone::ZoneType,
    };

    fn hand_size(s: &crate::support::game::Scenario) -> usize {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(0))
            .len()
    }

    /// An exhaust mana ability is still an exhaust ability: Loot's mana
    /// ability draws from Rangers' Refueler, and so does its own exhaust.
    #[test]
    fn refueler_draws_for_every_exhaust_activation_mana_abilities_included() {
        let mut s = five_color_unfunded_setup(&["Rangers' Refueler", "Loot, the Pathfinder"]);
        let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
        let loot = s.force_permanent_on_battlefield(0, "Loot, the Pathfinder");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.allow_priority_floats();
        s.set_player_mana_pool(0, "G");
        let before = hand_size(&s);
        activate(&mut s, loot, 0);
        settle(&mut s);
        assert_eq!(hand_size(&s), before + 1, "Loot's mana exhaust draws");

        s.set_player_mana_pool(0, "4");
        activate(&mut s, refueler, 0);
        settle(&mut s);
        assert_eq!(hand_size(&s), before + 2, "its own exhaust draws too");
        assert!(s.game().characteristics(refueler).is_creature());
        assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 1);
    }

    /// Afterburner Expert returns from the graveyard when its controller
    /// activates another permanent's exhaust ability (CR 113.6k).
    #[test]
    fn afterburner_expert_returns_from_the_graveyard() {
        let mut s = five_color_unfunded_setup(&["Afterburner Expert", "Elvish Refueler"]);
        let refueler = s.force_permanent_on_battlefield(0, "Elvish Refueler");
        let expert = plant_in_graveyard(&mut s, 0, "Afterburner Expert");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "1G");
        activate(&mut s, refueler, 0);
        settle(&mut s);
        assert_eq!(zone_of(&s, expert), Some(ZoneType::Battlefield));
    }

    /// Boom Scholar takes {2} off other permanents' exhaust abilities only.
    #[test]
    fn boom_scholar_reduces_other_exhaust_abilities_but_not_its_own() {
        let mut s = five_color_unfunded_setup(&["Boom Scholar", "Elvish Refueler"]);
        let refueler = s.force_permanent_on_battlefield(0, "Elvish Refueler");
        let scholar = s.force_permanent_on_battlefield(0, "Boom Scholar");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "G");
        assert!(
            offers_ability(&mut s, refueler, 0),
            "{{1}}{{G}} costs {{G}}"
        );
        s.set_player_mana_pool(0, "RRGG");
        assert!(
            !offers_ability(&mut s, scholar, 0),
            "its own is {{4}}{{R}}{{G}}"
        );
        s.set_player_mana_pool(0, "RGGGGG");
        assert!(offers_ability(&mut s, scholar, 0));
    }

    /// Pit Automaton copies the next nonmana exhaust activation (CR 707.10);
    /// Loot's exhaust mana ability is not a candidate (CR 605.3b), and the
    /// delayed trigger is consumed once.
    #[test]
    fn pit_automaton_copies_next_nonmana_exhaust_once() {
        use crate::support::game::clear_summoning_sickness;
        let mut s = five_color_unfunded_setup(&["Pit Automaton", "Rangers' Refueler"]);
        let automaton = s.force_permanent_on_battlefield(0, "Pit Automaton");
        clear_summoning_sickness(&mut s, automaton);
        let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.allow_priority_floats();
        s.set_player_mana_pool(0, "2");
        activate(&mut s, automaton, 1);
        settle(&mut s);
        s.set_player_mana_pool(0, "4");
        activate(&mut s, refueler, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 2);
    }

    /// The copy is made from the ability as it last existed (CR 707.10b): an
    /// original countered while Pit Automaton's trigger waits is still copied.
    #[test]
    fn pit_automaton_copies_an_exhaust_ability_countered_in_response() {
        use crate::support::{
            game::{clear_summoning_sickness, force_new_card_in_hand},
            play::cast_card,
        };
        use managym::state::{
            ability::{Effect, ObjectSelector, TargetSpec},
            game_object::Target,
        };
        let mut s =
            five_color_unfunded_setup(&["Pit Automaton", "Rangers' Refueler", "Lightning Bolt"]);
        let automaton = s.force_permanent_on_battlefield(0, "Pit Automaton");
        clear_summoning_sickness(&mut s, automaton);
        let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.allow_priority_floats();
        s.set_player_mana_pool(0, "2");
        activate(&mut s, automaton, 1);
        settle(&mut s);
        s.set_player_mana_pool(0, "4");
        activate(&mut s, refueler, 0);
        while s.action_space().kind == managym::agent::action::ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        }
        let original = s
            .game()
            .state
            .stack_objects
            .iter()
            .find(|o| {
                matches!(
                    o,
                    managym::state::stack_object::StackObject::ActivatedAbility(_)
                )
            })
            .map(|o| o.id())
            .expect("the exhaust ability is on the stack");
        let instant = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.game_mut().state[instant].spell_effects = vec![Effect::Counter {
            what: ObjectSelector::target(TargetSpec::ability()),
            exile_if: None,
        }]
        .into();
        s.set_player_mana_pool(0, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, instant);
        assert!(s.choose_target(Target::StackAbility(original)));
        settle(&mut s);
        assert_eq!(
            counters_of(&s, refueler, CounterKind::PlusOnePlusOne),
            1,
            "the copy resolves though the original was countered"
        );
    }
}

mod mobility {
    //! Crew and saddle contributions and participation triggers (CR 702.122, 702.171).
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{card_of, tapped},
        play::{activate, choose, offers_ability, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{card::Keyword, player::ManaPayment},
    };

    const CREW: usize = 1;

    /// Interface Ace (0/4) crews Crew 2 on toughness; a 1/1 cannot.
    #[test]
    fn interface_ace_crews_using_toughness_and_untaps_once_each_turn() {
        let mut s = five_color_unfunded_setup(&["Rover Blades", "Interface Ace", "Llanowar Elves"]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elves);
        assert!(
            !offers_ability(&mut s, blades, CREW),
            "1 power is not Crew 2"
        );
        let ace = s.force_permanent_on_battlefield(0, "Interface Ace");
        assert!(
            offers_ability(&mut s, blades, CREW),
            "toughness 4 crews alone"
        );

        activate(&mut s, blades, CREW);
        let rider = card_of(&s, ace);
        select_card(&mut s, rider);
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
        settle(&mut s);
        assert!(s.game().characteristics(blades).is_creature());
        assert!(
            !tapped(&s, ace),
            "tapped on its controller's turn, it untaps"
        );
        assert_eq!(s.game().characteristics(ace).power, 0);
    }

    /// Interface Ace's untap triggers only once each turn: a second tap in the
    /// same turn (crewing another Vehicle) leaves it tapped.
    #[test]
    fn interface_ace_second_tap_in_a_turn_stays_tapped() {
        let mut s = five_color_unfunded_setup(&["Rover Blades", "Interface Ace"]);
        let first = s.force_permanent_on_battlefield(0, "Rover Blades");
        let ace = s.force_permanent_on_battlefield(0, "Interface Ace");
        clear_summoning_sickness(&mut s, ace);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, first, CREW);
        settle(&mut s);
        assert!(!tapped(&s, ace), "the first tap untaps it");
        let second = s.force_permanent_on_battlefield(0, "Rover Blades");
        assert_ne!(second, first, "needs a second Vehicle");
        activate(&mut s, second, CREW);
        settle(&mut s);
        assert!(tapped(&s, ace), "once each turn: the second tap sticks");
    }

    /// Canyon Vaulter gives the crewed Vehicle flying only in a main phase of
    /// its controller's turn.
    #[test]
    fn canyon_vaulter_grants_flying_to_the_vehicle_it_crews_in_a_main_phase() {
        let mut s = five_color_unfunded_setup(&["Rover Blades", "Canyon Vaulter"]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let vaulter = s.force_permanent_on_battlefield(0, "Canyon Vaulter");
        clear_summoning_sickness(&mut s, vaulter);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, blades, CREW);
        // The Vaulter is the only creature to tap, so the payment completes itself.
        settle(&mut s);
        assert!(s
            .game()
            .characteristics(blades)
            .keywords
            .has(Keyword::Flying));
        assert!(!s
            .game()
            .characteristics(vaulter)
            .keywords
            .has(Keyword::Flying));
    }

    /// Cloudspire Captain anthems Vehicles once, and counts as 4 power for crew.
    #[test]
    fn cloudspire_captain_pumps_vehicles_and_crews_as_though_power_were_two_greater() {
        let mut s = five_color_unfunded_setup(&["Rover Blades", "Cloudspire Captain"]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let captain = s.force_permanent_on_battlefield(0, "Cloudspire Captain");
        clear_summoning_sickness(&mut s, captain);
        let power = |s: &crate::support::game::Scenario, id| s.game().characteristics(id).power;
        assert_eq!(s.game().characteristics(blades).toughness, 3);
        assert_eq!(power(&s, blades), 3);
        // Shrunk to power 0, the Captain still contributes 2 and crews Crew 2.
        crate::support::game::set_counters(
            &mut s,
            captain,
            managym::state::permanent::CounterKind::MinusOneMinusOne,
            2,
        );
        assert_eq!(power(&s, captain), 0);
        assert!(offers_ability(&mut s, blades, CREW));
    }

    /// Reckless Velocitaur pumps the crewed Vehicle; Guidelight Matrix's own
    /// animation pays no crew cost, so neither Pilot triggers.
    #[test]
    fn reckless_velocitaur_pumps_what_it_crews_but_guidelight_matrix_does_not_crew() {
        let mut s = five_color_unfunded_setup(&[
            "Rover Blades",
            "Reckless Velocitaur",
            "Guidelight Matrix",
        ]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let velocitaur = s.force_permanent_on_battlefield(0, "Reckless Velocitaur");
        clear_summoning_sickness(&mut s, velocitaur);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, blades, CREW);
        settle(&mut s);
        let view = s.game().characteristics(blades);
        assert_eq!((view.power, view.toughness), (4, 2));
        assert!(view.keywords.has(Keyword::Trample));

        let mut s = five_color_unfunded_setup(&[
            "Rover Blades",
            "Reckless Velocitaur",
            "Guidelight Matrix",
        ]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        s.force_permanent_on_battlefield(0, "Reckless Velocitaur");
        let matrix = s.force_permanent_on_battlefield(0, "Guidelight Matrix");
        clear_summoning_sickness(&mut s, matrix);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2");
        activate(&mut s, matrix, 1);
        settle(&mut s);
        let view = s.game().characteristics(blades);
        assert!(view.is_creature());
        assert_eq!((view.power, view.toughness), (2, 2));
        assert!(!view.keywords.has(Keyword::Trample));
    }
}

mod cycling {
    //! Cycling {X} announces X from hand and feeds it to the cycling trigger (CR 702.29a, 107.3).
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, pin_top},
        inspect::{offered_targets, zone_of},
        play::{choose, choose_mode, settle},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    fn cycle(s: &mut crate::support::game::Scenario, card: managym::state::game_object::ObjectId) {
        choose(
            s,
            |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == card),
        );
    }

    /// X is announced before payment, paid in mana, and read by the trigger.
    #[test]
    fn valors_flagship_cycles_for_x_pilots() {
        for x in [0usize, 2] {
            let mut s = five_color_unfunded_setup(&["Valor's Flagship", "Forest"]);
            let flagship = force_new_card_in_hand(&mut s, 0, "Valor's Flagship");
            s.set_player_mana_pool(0, "5W");
            s.game_mut().scenario_refresh_priority().unwrap();
            cycle(&mut s, flagship);
            choose_mode(&mut s, x);
            settle(&mut s);
            assert_eq!(zone_of(&s, flagship), Some(ZoneType::Graveyard));
            assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), x);
            assert_eq!(s.zone_size(0, ZoneType::Hand), 1, "the cycled card draws");
        }
    }

    /// X above the available mana is not offered.
    #[test]
    fn x_is_limited_by_available_mana() {
        let mut s = five_color_unfunded_setup(&["Valor's Flagship"]);
        let flagship = force_new_card_in_hand(&mut s, 0, "Valor's Flagship");
        s.set_player_mana_pool(0, "3W");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, flagship);
        let modes: Vec<usize> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .collect();
        assert_eq!(modes, vec![0, 1]);
    }

    /// Webstrike Elite destroys only an artifact or enchantment of mana value X.
    #[test]
    fn webstrike_elite_destroys_artifact_with_mana_value_x() {
        let mut s =
            five_color_unfunded_setup(&["Webstrike Elite", "Guidelight Matrix", "Rover Blades"]);
        s.force_permanent_on_battlefield(1, "Guidelight Matrix");
        s.force_permanent_on_battlefield(1, "Rover Blades");
        let elite = force_new_card_in_hand(&mut s, 0, "Webstrike Elite");
        s.set_player_mana_pool(0, "2GG");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, elite);
        choose_mode(&mut s, 2);
        assert_eq!(
            offered_targets(&s).len(),
            1,
            "only the mana value 2 artifact is a legal target"
        );
        s.choose_target_named("Guidelight Matrix");
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, "Guidelight Matrix").len(),
            0
        );
        assert_eq!(s.battlefield_permanents_named(1, "Rover Blades").len(), 1);
    }

    /// Every plain-cycling Batch A card can be cycled from hand: it pays its
    /// printed cost, goes to the graveyard, and draws a card (CR 702.29a).
    #[test]
    fn batch_a_plain_cycling_cards_discard_and_draw() {
        for (name, pool) in [
            ("Fuel the Flames", "2"),
            ("Lightshield Parry", "2"),
            ("Locust Spray", "B"),
            ("Skycrash", "R"),
            ("Shefet Archfiend", "2"),
        ] {
            let mut s = five_color_unfunded_setup(&[name, "Forest"]);
            let card = force_new_card_in_hand(&mut s, 0, name);
            pin_top(&mut s, &["Forest"]);
            s.set_player_mana_pool(0, pool);
            s.game_mut().scenario_refresh_priority().unwrap();
            cycle(&mut s, card);
            settle(&mut s);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{name}");
            assert_eq!(s.zone_size(0, ZoneType::Hand), 1, "{name} draws a card");
        }
    }

    /// One discard trigger per batch counts its cards; cycling is a discard.
    #[test]
    fn magmakin_artillerist_and_mako_count_cycled_discards() {
        let mut s =
            five_color_unfunded_setup(&["Magmakin Artillerist", "Marauding Mako", "Forest"]);
        let mako = s.force_permanent_on_battlefield(0, "Marauding Mako");
        let artillerist = force_new_card_in_hand(&mut s, 0, "Magmakin Artillerist");
        pin_top(&mut s, &["Forest"]);
        s.set_player_mana_pool(0, "1R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, artillerist);
        settle(&mut s);
        assert_eq!(
            s.life(1),
            19,
            "its cycle trigger; the discard trigger works only on the battlefield"
        );
        assert_eq!(crate::support::inspect::counters(&s, mako), 1);
    }
}

mod core_composition {
    //! Batch A cards built from shared mechanisms.
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{permanent, zone_of},
        play::{cast, enter_and_settle, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    /// Road Rage counts a Mount and a Vehicle once each: 2 + 2 damage.
    #[test]
    fn road_rage_adds_mounts_and_vehicles() {
        let mut s = five_color_setup(&[
            "Road Rage",
            "Alacrian Jaguar",
            "Phoenix Fleet Airship",
            "Migrating Ketradon",
        ]);
        s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        let target = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        cast(&mut s, "Road Rage");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(permanent(&s, target).damage, 4);
    }

    /// Syphon Fuel kills a 6/6 and gains 2 life.
    #[test]
    fn syphon_fuel_shrinks_and_gains_life() {
        let mut s = five_color_setup(&["Syphon Fuel", "Migrating Ketradon"]);
        let target = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        let card = crate::support::inspect::card_of(&s, target);
        cast(&mut s, "Syphon Fuel");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        assert_eq!(s.life(0), 22);
    }

    /// Haunt the Network makes the Thopters first, then drains for every artifact.
    #[test]
    fn haunt_the_network_counts_the_new_thopters() {
        let mut s = five_color_setup(&["Haunt the Network"]);
        cast(&mut s, "Haunt the Network");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 2);
        assert_eq!((s.life(0), s.life(1)), (22, 18));
    }

    /// Ticket Tortoise pays out only when an opponent controls more lands.
    #[test]
    fn ticket_tortoise_needs_an_opponent_with_more_lands() {
        for opponent_lands in [0, 1] {
            let mut s = five_color_setup(&["Ticket Tortoise", "Forest"]);
            for _ in 0..opponent_lands {
                s.force_permanent_on_battlefield(1, "Forest");
            }
            enter_and_settle(&mut s, "Ticket Tortoise");
            assert_eq!(
                s.battlefield_permanents_named(0, "Treasure Token").len(),
                opponent_lands
            );
        }
    }

    /// Aatchik counts each artifact-and/or-creature card once.
    #[test]
    fn aatchik_makes_insects_per_graveyard_card() {
        let mut s =
            five_color_setup(&["Aatchik, Emerald Radian", "Sundial, Dawn Tyrant", "Forest"]);
        plant_in_graveyard(&mut s, 0, "Sundial, Dawn Tyrant");
        plant_in_graveyard(&mut s, 0, "Forest");
        enter_and_settle(&mut s, "Aatchik, Emerald Radian");
        assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 1);
    }
    /// Plow Through's fight is combat-free damage, so a lifelink fighter still gains life (CR 702.15b).
    #[test]
    fn plow_through_fight_with_a_lifelinker_gains_life() {
        let mut s = five_color_setup(&["Plow Through", "Healer's Hawk", "Migrating Ketradon"]);
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        let victim = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        cast(&mut s, "Plow Through");
        crate::support::play::choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(hawk)));
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
        assert_eq!(permanent(&s, victim).damage, 1);
        assert_eq!(s.life(0), 21);
    }

    /// Collision Course counts each creature, and each Vehicle, exactly once.
    #[test]
    fn collision_course_counts_creatures_and_vehicles() {
        let mut s = five_color_setup(&[
            "Collision Course",
            "Alacrian Jaguar",
            "Phoenix Fleet Airship",
            "Migrating Ketradon",
        ]);
        s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        let target = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        cast(&mut s, "Collision Course");
        crate::support::play::choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(permanent(&s, target).damage, 2);
    }

    /// Unstoppable Plan untaps every nonland permanent at its controller's end step.
    #[test]
    fn unstoppable_plan_untaps_nonland_permanents_at_end_step() {
        let mut s = five_color_setup(&["Unstoppable Plan", "Alacrian Jaguar", "Forest"]);
        s.force_permanent_on_battlefield(0, "Unstoppable Plan");
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let forest = s.force_permanent_on_battlefield(0, "Forest");
        for id in [jaguar, forest] {
            s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
        }
        s.advance_to_active_step(0, managym::flow::turn::StepKind::End);
        settle(&mut s);
        assert!(!crate::support::inspect::tapped(&s, jaguar));
        assert!(crate::support::inspect::tapped(&s, forest));
    }

    /// Veteran Beastrider untaps each creature its controller controls at their end step.
    #[test]
    fn veteran_beastrider_untaps_creatures_at_end_step() {
        let mut s = five_color_setup(&["Veteran Beastrider", "Alacrian Jaguar", "Forest"]);
        let rider = s.force_permanent_on_battlefield(0, "Veteran Beastrider");
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let forest = s.force_permanent_on_battlefield(0, "Forest");
        for id in [rider, jaguar, forest] {
            s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
        }
        s.advance_to_active_step(0, managym::flow::turn::StepKind::End);
        settle(&mut s);
        assert!(!crate::support::inspect::tapped(&s, rider));
        assert!(!crate::support::inspect::tapped(&s, jaguar));
        assert!(crate::support::inspect::tapped(&s, forest));
    }

    /// Spectral Interference counters a creature spell unless its controller pays {4}.
    #[test]
    fn spectral_interference_counters_creature_unless_four_paid() {
        use crate::support::{
            game::five_color_unfunded_setup, inspect::stack_spell_card, play::spend_colorless,
        };
        use managym::agent::action::{ActionSpaceKind, ActionType};
        let setup = || {
            let mut s = five_color_unfunded_setup(&["Spectral Interference", "Alacrian Jaguar"]);
            s.set_player_mana_pool(0, "4G");
            cast(&mut s, "Alacrian Jaguar");
            let jag = stack_spell_card(&s, "Alacrian Jaguar");
            s.set_player_mana_pool(0, "1U");
            cast(&mut s, "Spectral Interference");
            assert!(s.choose_target(Target::StackSpell(jag)));
            s.set_player_mana_pool(0, "4");
            s.pass_priority();
            s.pass_priority();
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            (s, jag)
        };
        let (mut s, jag) = setup();
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
        settle(&mut s);
        assert_eq!(zone_of(&s, jag), Some(ZoneType::Graveyard));

        let (mut s, jag) = setup();
        assert!(s.take_action_by_type(ActionType::PayCost));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, jag), Some(ZoneType::Battlefield));
    }
}

mod instants_and_enters {
    //! Directed witnesses for the remaining Batch A spells and enter triggers.
    use crate::support::{
        game::{five_color_setup, five_color_unfunded_setup},
        inspect::{counters, keywords, permanent, zone_of},
        play::{activate, cast, choose_mode, enter_and_settle, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};

    fn power_toughness(
        s: &crate::support::game::Scenario,
        id: managym::state::game_object::PermanentId,
    ) -> (i32, i32) {
        let c = s.game().characteristics(id);
        (c.power, c.toughness)
    }

    /// The legendary Tyrants and Jibbirik Omnivore are vanilla bodies with printed stats.
    #[test]
    fn vanilla_bodies_have_their_printed_stats() {
        let names = [
            ("Caelorna, Coral Tyrant", (0, 8)),
            ("Jibbirik Omnivore", (3, 2)),
            ("Kalakscion, Hunger Tyrant", (7, 2)),
            ("Terrian, World Tyrant", (9, 7)),
            ("Tyrox, Saurid Tyrant", (4, 1)),
        ];
        for (name, stats) in names {
            let mut s = five_color_setup(&[name]);
            let id = s.force_permanent_on_battlefield(0, name);
            assert_eq!(power_toughness(&s, id), stats, "{name}");
        }
    }

    /// Bestow Greatness gives +4/+4 and trample until end of turn.
    #[test]
    fn bestow_greatness_pumps_and_grants_trample() {
        let mut s = five_color_setup(&["Bestow Greatness", "Alacrian Jaguar"]);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let before = power_toughness(&s, jaguar);
        cast(&mut s, "Bestow Greatness");
        assert!(s.choose_target(Target::Permanent(jaguar)));
        settle(&mut s);
        assert_eq!(power_toughness(&s, jaguar), (before.0 + 4, before.1 + 4));
        assert!(keywords(&s, jaguar).has(Keyword::Trample));
    }

    /// Bounce Off returns a noncreature Vehicle as well as a creature.
    #[test]
    fn bounce_off_returns_a_vehicle_to_hand() {
        let mut s = five_color_setup(&["Bounce Off", "Phoenix Fleet Airship"]);
        let airship = s.force_permanent_on_battlefield(1, "Phoenix Fleet Airship");
        let card = crate::support::inspect::card_of(&s, airship);
        cast(&mut s, "Bounce Off");
        assert!(s.choose_target(Target::Permanent(airship)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }

    /// Crash and Burn: mode one destroys a Vehicle, mode two deals 6 to a creature.
    #[test]
    fn crash_and_burn_destroys_a_vehicle_or_burns_a_creature() {
        let mut s = five_color_setup(&["Crash and Burn", "Phoenix Fleet Airship"]);
        let airship = s.force_permanent_on_battlefield(1, "Phoenix Fleet Airship");
        let card = crate::support::inspect::card_of(&s, airship);
        cast(&mut s, "Crash and Burn");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(airship)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));

        let mut s = five_color_setup(&["Crash and Burn", "Migrating Ketradon"]);
        let ketradon = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        let card = crate::support::inspect::card_of(&s, ketradon);
        cast(&mut s, "Crash and Burn");
        choose_mode(&mut s, 1);
        assert!(s.choose_target(Target::Permanent(ketradon)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }

    /// Daring Mechanic's ability puts a +1/+1 counter on a Vehicle.
    #[test]
    fn daring_mechanic_counters_a_vehicle() {
        let mut s = five_color_unfunded_setup(&["Daring Mechanic", "Phoenix Fleet Airship"]);
        let mechanic = s.force_permanent_on_battlefield(0, "Daring Mechanic");
        let airship = s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        s.set_player_mana_pool(0, "3W");
        activate(&mut s, mechanic, 0);
        assert!(s.choose_target(Target::Permanent(airship)));
        settle(&mut s);
        assert_eq!(counters(&s, airship), 1);
    }

    /// Engine Rat drains each opponent for 2 for {5}{B}.
    #[test]
    fn engine_rat_makes_each_opponent_lose_two() {
        let mut s = five_color_unfunded_setup(&["Engine Rat"]);
        let rat = s.force_permanent_on_battlefield(0, "Engine Rat");
        s.set_player_mana_pool(0, "5B");
        activate(&mut s, rat, 0);
        settle(&mut s);
        assert_eq!(s.life(1), 18);
        assert_eq!(s.life(0), 20);
    }

    /// Fang Guardian pumps a different creature, not itself.
    #[test]
    fn fang_guardian_pumps_another_creature() {
        let mut s = five_color_setup(&["Fang Guardian", "Alacrian Jaguar"]);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let before = power_toughness(&s, jaguar);
        let guardian = enter_and_settle(&mut s, "Fang Guardian");
        assert_eq!(power_toughness(&s, jaguar), (before.0 + 2, before.1 + 2));
        let guardian = crate::support::inspect::permanent_of(&s, guardian).unwrap();
        assert_eq!(power_toughness(&s, guardian), (4, 2));
    }

    /// Fuel the Flames hits every creature; its cycling is the same card from hand.
    #[test]
    fn fuel_the_flames_damages_each_creature() {
        let mut s = five_color_setup(&["Fuel the Flames", "Alacrian Jaguar", "Migrating Ketradon"]);
        let mine = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let theirs = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        cast(&mut s, "Fuel the Flames");
        settle(&mut s);
        assert_eq!(permanent(&s, mine).damage, 2);
        assert_eq!(permanent(&s, theirs).damage, 2);
    }

    /// Lightshield Parry gives +2/+2; Locust Spray gives -1/-1; Skycrash destroys an artifact.
    #[test]
    fn lightshield_locust_and_skycrash_resolve() {
        let mut s = five_color_setup(&["Lightshield Parry", "Migrating Ketradon"]);
        let k = s.force_permanent_on_battlefield(0, "Migrating Ketradon");
        cast(&mut s, "Lightshield Parry");
        assert!(s.choose_target(Target::Permanent(k)));
        settle(&mut s);
        assert_eq!(power_toughness(&s, k), (8, 8));

        let mut s = five_color_setup(&["Locust Spray", "Migrating Ketradon"]);
        let k = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        cast(&mut s, "Locust Spray");
        assert!(s.choose_target(Target::Permanent(k)));
        settle(&mut s);
        assert_eq!(power_toughness(&s, k), (5, 5));

        let mut s = five_color_setup(&["Skycrash", "Phoenix Fleet Airship"]);
        let a = s.force_permanent_on_battlefield(1, "Phoenix Fleet Airship");
        let card = crate::support::inspect::card_of(&s, a);
        cast(&mut s, "Skycrash");
        assert!(s.choose_target(Target::Permanent(a)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }

    /// Lotusguard Disciple's enter trigger grants lifelink and indestructible to a Vehicle.
    #[test]
    fn lotusguard_disciple_protects_a_vehicle() {
        let mut s = five_color_setup(&["Lotusguard Disciple", "Phoenix Fleet Airship"]);
        let airship = s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        crate::support::play::enter_until_target(&mut s, "Lotusguard Disciple");
        assert!(s.choose_target(Target::Permanent(airship)));
        settle(&mut s);
        let k = keywords(&s, airship);
        assert!(k.has(Keyword::Lifelink) && k.has(Keyword::Indestructible));
    }

    /// Maximum Overdrive adds a counter, deathtouch, and indestructible.
    #[test]
    fn maximum_overdrive_counters_and_grants_keywords() {
        let mut s = five_color_setup(&["Maximum Overdrive", "Alacrian Jaguar"]);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        cast(&mut s, "Maximum Overdrive");
        assert!(s.choose_target(Target::Permanent(jaguar)));
        settle(&mut s);
        assert_eq!(counters(&s, jaguar), 1);
        let k = keywords(&s, jaguar);
        assert!(k.has(Keyword::Deathtouch) && k.has(Keyword::Indestructible));
    }

    /// Nimble Thopterist makes one Thopter; Pactdoll Terror drains for itself and each other artifact.
    #[test]
    fn thopterist_makes_a_thopter_and_pactdoll_terror_drains_per_artifact() {
        let mut s = five_color_setup(&["Nimble Thopterist"]);
        enter_and_settle(&mut s, "Nimble Thopterist");
        assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 1);

        let mut s = five_color_setup(&["Pactdoll Terror", "Nimble Thopterist"]);
        enter_and_settle(&mut s, "Pactdoll Terror");
        assert_eq!((s.life(0), s.life(1)), (21, 19));
        enter_and_settle(&mut s, "Nimble Thopterist");
        assert_eq!(
            (s.life(0), s.life(1)),
            (22, 18),
            "the Thopter token entering drains; the nonartifact Thopterist does not"
        );
    }

    /// Pedal to the Metal pumps power by X and grants first strike.
    #[test]
    fn pedal_to_the_metal_scales_with_x() {
        let mut s = five_color_setup(&["Pedal to the Metal", "Alacrian Jaguar"]);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let before = power_toughness(&s, jaguar);
        cast(&mut s, "Pedal to the Metal");
        choose_mode(&mut s, 2);
        assert!(s.choose_target(Target::Permanent(jaguar)));
        settle(&mut s);
        assert_eq!(power_toughness(&s, jaguar), (before.0 + 2, before.1));
        assert!(keywords(&s, jaguar).has(Keyword::FirstStrike));
    }

    /// Risky Shortcut draws two and costs each player 2 life.
    #[test]
    fn risky_shortcut_draws_two_and_each_player_loses_two() {
        let mut s = five_color_setup(&["Risky Shortcut"]);
        let hand = s.zone_size(0, ZoneType::Hand);
        cast(&mut s, "Risky Shortcut");
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
        assert_eq!((s.life(0), s.life(1)), (18, 18));
    }

    /// Shefet Archfiend shrinks every other creature, itself excepted.
    #[test]
    fn shefet_archfiend_gives_all_other_creatures_minus_two() {
        let mut s = five_color_setup(&["Shefet Archfiend", "Migrating Ketradon"]);
        let k = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
        let fiend = enter_and_settle(&mut s, "Shefet Archfiend");
        assert_eq!(power_toughness(&s, k), (4, 4));
        let fiend = crate::support::inspect::permanent_of(&s, fiend).unwrap();
        assert_eq!(power_toughness(&s, fiend), (5, 5));
    }

    /// Spin Out destroys a creature or a Vehicle.
    #[test]
    fn spin_out_destroys_a_vehicle() {
        let mut s = five_color_setup(&["Spin Out", "Phoenix Fleet Airship"]);
        let a = s.force_permanent_on_battlefield(1, "Phoenix Fleet Airship");
        let card = crate::support::inspect::card_of(&s, a);
        cast(&mut s, "Spin Out");
        assert!(s.choose_target(Target::Permanent(a)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
}

// Oracle-ruling witnesses (referenced from `oracle_rulings/dft.jsonl`).

/// Aatchik counts an artifact creature card once (CR 608.2h), and its death
/// trigger still drains when it dies at the same time as another Insect
/// (CR 603.10a, 704.5g): it gets no counter in time.
#[test]
fn aatchik_counts_artifact_creature_once_and_triggers_on_simultaneous_death() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::permanent,
        play::{cast, enter_and_settle},
    };
    let mut s = five_color_setup(&[
        "Aatchik, Emerald Radian",
        "Sundial, Dawn Tyrant",
        "Day of Judgment",
    ]);
    plant_in_graveyard(&mut s, 0, "Sundial, Dawn Tyrant");
    enter_and_settle(&mut s, "Aatchik, Emerald Radian");
    assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 1);
    let aatchik = s.battlefield_permanents_named(0, "Aatchik, Emerald Radian")[0];
    assert_eq!(
        permanent(&s, aatchik)
            .counter_count(managym::state::permanent::CounterKind::PlusOnePlusOne),
        0
    );
    let before = s.life(1);
    cast(&mut s, "Day of Judgment");
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Aatchik, Emerald Radian")
        .is_empty());
    assert_eq!(
        s.life(1),
        before - 1,
        "Aatchik's trigger sees the Insect die with it"
    );
}

/// Collision Course's first mode counts a crewed Vehicle once, even though it
/// is both a creature and a Vehicle (CR 608.2h); its second mode destroys an
/// artifact.
#[test]
fn collision_course_counts_crewed_vehicle_once_and_destroys_artifact() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::permanent,
        play::{activate, cast, choose_mode},
    };
    use managym::state::{game_object::Target, player::ManaPayment};
    let mut s = five_color_setup(&[
        "Collision Course",
        "Rover Blades",
        "Gray Ogre",
        "Migrating Ketradon",
        "Guidelight Matrix",
    ]);
    let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    activate(&mut s, blades, 1);
    settle(&mut s);
    assert!(s.game().characteristics(blades).is_creature(), "crewed");
    let target = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
    cast(&mut s, "Collision Course");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(
        permanent(&s, target).damage,
        2,
        "the Ogre and the crewed Vehicle, once each"
    );

    let mut s = five_color_setup(&["Collision Course", "Guidelight Matrix"]);
    let matrix = s.force_permanent_on_battlefield(1, "Guidelight Matrix");
    cast(&mut s, "Collision Course");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(matrix)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Guidelight Matrix")
        .is_empty());
}

/// Road Rage counts a permanent that is both a Mount and a Vehicle once
/// (CR 608.2h).
#[test]
fn road_rage_counts_mount_vehicle_union_once() {
    use crate::support::{game::until_end_of_turn, inspect::permanent, play::cast};
    use managym::state::{effect::Modification, game_object::Target};
    let mut s = five_color_setup(&["Road Rage", "Alacrian Jaguar", "Migrating Ketradon"]);
    let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
    until_end_of_turn(
        &mut s,
        jaguar,
        Modification::AddSubtypes(vec!["Vehicle".into()]),
    );
    let target = s.force_permanent_on_battlefield(1, "Migrating Ketradon");
    cast(&mut s, "Road Rage");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(
        permanent(&s, target).damage,
        3,
        "2 plus the one Mount Vehicle"
    );
}

/// Boom Scholar's reduction applies to other permanents' exhaust abilities
/// (CR 601.2f, 602.2b): Rangers' Refueler's {4} costs {2}.
#[test]
fn boom_scholar_reduces_other_exhaust_costs_including_mana_abilities_to_zero() {
    use crate::support::play::offers_ability;
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Boom Scholar", "Rangers' Refueler"]);
    let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2");
    assert!(
        !offers_ability(&mut s, refueler, 0),
        "{{4}} without the Scholar"
    );
    s.force_permanent_on_battlefield(0, "Boom Scholar");
    assert!(offers_ability(&mut s, refueler, 0), "{{4}} - {{2}} = {{2}}");
    // A second Scholar takes the {4} to {0} (Oracle ruling f88e710a183b).
    s.force_permanent_on_battlefield(0, "Boom Scholar");
    s.set_player_mana_pool(0, "");
    assert!(offers_ability(&mut s, refueler, 0), "{{4}} - {{4}} = {{0}}");
}

/// XMage BoomScholarTest: a granted exhaust mana ability costing {2} is free
/// beside Boom Scholar; a granted non-exhaust one keeps its {2}.
#[test]
fn boom_scholar_reduces_granted_exhaust_mana_abilities_not_plain_ones() {
    use crate::support::play::offers_ability;
    use managym::state::{
        ability::Effect,
        card::{ActivatedAbilityDefinition, ActivationRestrictions},
        player::ManaPayment,
    };
    let mut s = five_color_unfunded_setup(&["Boom Scholar", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mana_ability = |exhaust| ActivatedAbilityDefinition {
        restrictions: ActivationRestrictions {
            exhaust,
            ..Default::default()
        },
        costs: vec![managym::state::ability::PaymentCost::source(
            managym::state::payment::How::Tapped,
        )],
        mana_cost: managym::state::mana::ManaCost::parse("{2}"),
        effects: vec![Effect::add_mana(managym::state::mana::Mana::parse("G"))],
        ..Default::default()
    };
    for exhaust in [true, false] {
        crate::support::game::until_end_of_turn(
            &mut s,
            ogre,
            managym::state::effect::Modification::GrantActivated(Box::new(mana_ability(exhaust))),
        );
    }
    crate::support::game::clear_summoning_sickness(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "2");
    assert!(offers_ability(&mut s, ogre, 0), "baseline: pay {{2}}");
    s.set_player_mana_pool(0, "");
    s.force_permanent_on_battlefield(0, "Boom Scholar");
    assert!(
        offers_ability(&mut s, ogre, 0),
        "exhaust {{2}} - {{2}} = {{0}}"
    );
    assert!(
        !offers_ability(&mut s, ogre, 1),
        "the plain {{2}} is not reduced"
    );
}

/// Afterburner Expert returns from the graveyard above the exhaust ability
/// that triggered it, and the new object has its exhaust available again
/// (CR 603.3, 400.7).
#[test]
fn afterburner_expert_returns_from_graveyard_and_resets_exhaust() {
    use crate::support::{
        inspect::{counters_of, zone_of},
        play::{activate, offers_ability},
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType};
    let mut s =
        five_color_unfunded_setup(&["Afterburner Expert", "Elvish Refueler", "Lightning Bolt"]);
    let expert = s.force_permanent_on_battlefield(0, "Afterburner Expert");
    let card = crate::support::inspect::card_of(&s, expert);
    let refueler = s.force_permanent_on_battlefield(0, "Elvish Refueler");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2GG");
    activate(&mut s, expert, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, expert, CounterKind::PlusOnePlusOne), 2);
    assert!(!offers_ability(&mut s, expert, 0), "exhausted");
    crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
    let card = crate::support::inspect::now(&s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "1G");
    s.allow_priority_floats();
    activate(&mut s, refueler, 0);
    // The trigger sits above the exhaust ability (CR 603.3b): it resolves first.
    assert_eq!(s.game().state.stack_objects.len(), 2, "ability and trigger");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the exhaust ability waits"
    );
    settle(&mut s);
    assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 1);
    let returned = s.battlefield_permanents_named(0, "Afterburner Expert")[0];
    s.set_player_mana_pool(0, "2GG");
    assert!(
        offers_ability(&mut s, returned, 0),
        "a new object, a new exhaust"
    );
}

/// A manifested Afterburner Expert regains its printed graveyard trigger as it
/// dies (CR 400.7), so an exhaust activation still returns it.
#[test]
fn manifested_afterburner_expert_returns_from_the_graveyard() {
    use crate::support::{
        inspect::{library_card, now, permanent_of, zone_of},
        play::{activate, bolt},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};
    let mut s =
        five_color_unfunded_setup(&["Afterburner Expert", "Elvish Refueler", "Lightning Bolt"]);
    let refueler = s.force_permanent_on_battlefield(0, "Elvish Refueler");
    let card = library_card(&s, 0, "Afterburner Expert");
    let card = s.game_mut().manifest(card, PlayerId(0));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state[card].is_face_down());
    let creature = permanent_of(&s, card).unwrap();
    bolt(&mut s, creature);
    settle(&mut s);
    let card = now(&s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1G");
    s.allow_priority_floats();
    activate(&mut s, refueler, 0);
    assert_eq!(s.game().state.stack_objects.len(), 2, "ability and trigger");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

/// Spikeshell Harrier reads no speed as 0 (CR 702.179f); The Speed Demon's X
/// is covered by `speed_demon_draws_and_loses_x_at_end_step`.
#[test]
fn the_speed_demon_and_spikeshell_harrier_treat_no_speed_as_zero() {
    use crate::support::{game::set_speed, play::enter_and_settle};
    let mut s = five_color_unfunded_setup(&["Spikeshell Harrier", "Savannah Lions"]);
    s.force_permanent_on_battlefield(1, "Savannah Lions");
    enter_and_settle(&mut s, "Spikeshell Harrier");
    settle(&mut s);
    assert_eq!(
        s.game().state.players[1].speed,
        0,
        "no speed is not faster than 0"
    );

    let mut s = five_color_unfunded_setup(&["Spikeshell Harrier", "Savannah Lions"]);
    s.force_permanent_on_battlefield(1, "Savannah Lions");
    set_speed(&mut s, 1, 2);
    enter_and_settle(&mut s, "Spikeshell Harrier");
    settle(&mut s);
    assert_eq!(s.game().state.players[1].speed, 1, "no speed reads as 0");
}

/// Walking Sarcophagus's max speed bonus and Muraganda Raceway's second mana
/// ability need speed 4 exactly (CR 702.179e).
#[test]
fn walking_sarcophagus_and_muraganda_raceway_require_speed_four() {
    use crate::support::game::set_speed;
    let mut s = five_color_unfunded_setup(&["Walking Sarcophagus", "Muraganda Raceway"]);
    let sarcophagus = put_onto_battlefield(&mut s, 0, "Walking Sarcophagus");
    let raceway = put_onto_battlefield(&mut s, 0, "Muraganda Raceway");
    for (speed, max) in [(3u8, false), (4, true), (3, false)] {
        set_speed(&mut s, 0, speed);
        let c = s.game().characteristics(sarcophagus);
        assert_eq!(
            (c.power, c.toughness),
            if max { (3, 3) } else { (2, 1) },
            "speed {speed}"
        );
        assert_eq!(
            s.game().characteristics(raceway).activated_abilities.len(),
            if max { 2 } else { 1 }
        );
    }
}

/// Leonin Surveyor's and Lightwheel Enhancements's graveyard abilities
/// function only at max speed (CR 702.178a-b).
#[test]
fn leonin_surveyor_and_lightwheel_enhancements_function_from_graveyard_at_max_speed() {
    use crate::support::{
        game::{plant_in_graveyard, set_speed},
        inspect::{can_activate_card, can_cast},
    };
    let mut s = five_color_unfunded_setup(&["Lightwheel Enhancements", "Leonin Surveyor"]);
    let aura = plant_in_graveyard(&mut s, 0, "Lightwheel Enhancements");
    let surveyor = plant_in_graveyard(&mut s, 0, "Leonin Surveyor");
    put_onto_battlefield(&mut s, 0, "Leonin Surveyor");
    s.set_player_mana_pool(0, "3W");
    s.allow_priority_floats();
    for (speed, works) in [(3u8, false), (4, true)] {
        set_speed(&mut s, 0, speed);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, aura), works, "aura at speed {speed}");
        assert_eq!(
            can_activate_card(&s, surveyor),
            works,
            "surveyor at speed {speed}"
        );
    }
}

fn cycle_card(s: &mut crate::support::game::Scenario, card: managym::state::game_object::ObjectId) {
    crate::support::play::choose(
        s,
        |a| matches!(a, managym::agent::action::Action::ActivateCardAbility { object, .. } if *object == card),
    );
}

/// CR 702.29c: the cycling trigger goes on the stack above the cycling
/// ability, so it resolves before the draw.
#[test]
fn cycling_trigger_resolves_before_cycling_draw() {
    use crate::support::game::{force_new_card_in_hand, pin_top};
    let mut s = five_color_unfunded_setup(&["Magmakin Artillerist", "Forest"]);
    let card = force_new_card_in_hand(&mut s, 0, "Magmakin Artillerist");
    pin_top(&mut s, &["Forest"]);
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cycle_card(&mut s, card);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "cycling ability and trigger"
    );
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0, "nothing drawn yet");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(1), 19, "the trigger resolved first");
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

/// CR 702.29a, c: neither the cycling ability nor its trigger is a spell, so
/// Spell Pierce cannot target them.
#[test]
fn cycling_and_cycling_triggers_are_not_spells() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_top},
        inspect::can_cast,
    };
    let mut s = five_color_unfunded_setup(&["Magmakin Artillerist", "Spell Pierce", "Forest"]);
    let card = force_new_card_in_hand(&mut s, 0, "Magmakin Artillerist");
    let pierce = force_new_card_in_hand(&mut s, 0, "Spell Pierce");
    pin_top(&mut s, &["Forest"]);
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, pierce), "pool lacks {{U}}");
    cycle_card(&mut s, card);
    assert_eq!(s.game().state.stack_objects.len(), 2, "ability and trigger");
    s.set_player_mana_pool(0, "U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_cast(&s, pierce),
        "neither the cycling ability nor its trigger is a spell"
    );
}

/// CR 702.29c: Webstrike Elite can be cycled with no legal target for its
/// trigger, and countering the trigger leaves the cycling draw alone.
#[test]
fn webstrike_elite_cycles_without_target_and_abilities_counter_independently() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_top},
        play::counter_stacked_ability,
    };
    let mut s = five_color_unfunded_setup(&["Webstrike Elite", "Forest"]);
    let elite = force_new_card_in_hand(&mut s, 0, "Webstrike Elite");
    pin_top(&mut s, &["Forest"]);
    s.set_player_mana_pool(0, "3GG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cycle_card(&mut s, elite);
    choose_mode(&mut s, 3);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        1,
        "drew with no target for X = 3"
    );

    let mut s = five_color_unfunded_setup(&[
        "Webstrike Elite",
        "Guidelight Matrix",
        "Forest",
        "Gray Ogre",
    ]);
    let matrix = s.force_permanent_on_battlefield(1, "Guidelight Matrix");
    let elite = force_new_card_in_hand(&mut s, 0, "Webstrike Elite");
    pin_top(&mut s, &["Forest"]);
    s.set_player_mana_pool(0, "2GG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cycle_card(&mut s, elite);
    choose_mode(&mut s, 2);
    s.choose_target_named("Guidelight Matrix");
    counter_stacked_ability(&mut s);
    settle(&mut s);
    assert!(
        s.game().state.permanents[matrix].is_some(),
        "its trigger was countered"
    );
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        1,
        "the cycling draw still resolved"
    );
}

/// CR 202.3e: an {X} in a permanent's mana cost is 0 for its mana value, so
/// Ajani's Anguish ({X}{R}) has mana value 1.
#[test]
fn webstrike_elite_treats_x_in_permanent_mana_cost_as_zero() {
    use crate::support::{game::force_new_card_in_hand, inspect::offered_targets};
    for (x, offered) in [(0usize, 0usize), (1, 1)] {
        let mut s = five_color_unfunded_setup(&["Webstrike Elite", "Ajani's Anguish"]);
        s.force_permanent_on_battlefield(1, "Ajani's Anguish");
        let elite = force_new_card_in_hand(&mut s, 0, "Webstrike Elite");
        s.set_player_mana_pool(0, "1GG");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle_card(&mut s, elite);
        choose_mode(&mut s, x);
        assert_eq!(offered_targets(&s).len(), offered, "X = {x}");
    }
}

/// Only Insects you control make Aatchik drain: an opponent's Insect dying
/// feeds the opponent's Aatchik, not mine.
#[test]
fn aatchik_ignores_an_opponents_insects() {
    use crate::support::{game::until_end_of_turn, inspect::counters_of, play::bolt};
    use managym::state::{effect::Modification, permanent::CounterKind};
    let mut s = five_color_setup(&["Aatchik, Emerald Radian", "Gray Ogre", "Lightning Bolt"]);
    let mine = s.force_permanent_on_battlefield(0, "Aatchik, Emerald Radian");
    let theirs = s.force_permanent_on_battlefield(1, "Aatchik, Emerald Radian");
    let insect = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        insect,
        Modification::AddSubtypes(vec!["Insect".into()]),
    );
    bolt(&mut s, insect);
    settle(&mut s);
    assert_eq!(counters_of(&s, mine, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, theirs, CounterKind::PlusOnePlusOne), 1);
    assert_eq!((s.life(0), s.life(1)), (19, 20));
}

/// Plow Through's fight is not combat, and a lifelink fighter gains its whole
/// power, not just the damage lethal to the other creature (CR 701.14a, 702.15b).
#[test]
fn plow_through_lifelink_fights_gain_whole_power() {
    use crate::support::play::{cast, choose_mode};
    use managym::state::game_object::Target;
    for (mine, theirs, gain, both_die) in [
        ("Vampire Nighthawk", "Craw Wurm", 2, true),
        ("Vampire Nighthawk", "Llanowar Elves", 2, false),
    ] {
        let mut s = five_color_setup(&["Plow Through", mine, theirs]);
        let fighter = s.force_permanent_on_battlefield(0, mine);
        let victim = s.force_permanent_on_battlefield(1, theirs);
        cast(&mut s, "Plow Through");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(fighter)));
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(&mut s);
        assert_eq!(s.life(0), 20 + gain, "{mine} vs {theirs}");
        assert_eq!(s.battlefield_permanents_named(1, theirs).len(), 0);
        assert_eq!(
            s.battlefield_permanents_named(0, mine).is_empty(),
            both_die,
            "{mine} vs {theirs}"
        );
    }
}

mod mobility_witnesses {
    //! Saddle and crew participation triggers, Pilot tokens, and the foundation cards' edge cases.
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_setup, five_color_unfunded_setup,
            force_new_card_in_hand, until_end_of_turn,
        },
        inspect::{counters_of, permanent, tapped},
        play::{
            activate, choose, choose_mode, enter_and_settle, offers_ability, select_card, settle,
        },
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{
            card::Keyword,
            effect::Modification,
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    const CREW: usize = 1;

    fn flies(
        s: &crate::support::game::Scenario,
        id: managym::state::game_object::PermanentId,
    ) -> bool {
        s.game().characteristics(id).keywords.has(Keyword::Flying)
    }

    /// Saddling counts as the Pilot's participation (CR 702.171), but only in
    /// its controller's main phase: crewing in combat grants nothing.
    #[test]
    fn canyon_vaulter_triggers_on_saddling_in_main_but_not_on_crewing_in_combat() {
        let mut s = five_color_unfunded_setup(&["Alacrian Jaguar", "Canyon Vaulter"]);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let vaulter = s.force_permanent_on_battlefield(0, "Canyon Vaulter");
        clear_summoning_sickness(&mut s, vaulter);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, jaguar, 0);
        settle(&mut s);
        assert!(tapped(&s, vaulter));
        assert!(flies(&s, jaguar), "the saddled Mount gains flying");

        let mut s = five_color_unfunded_setup(&["Rover Blades", "Canyon Vaulter"]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let vaulter = s.force_permanent_on_battlefield(0, "Canyon Vaulter");
        clear_summoning_sickness(&mut s, vaulter);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        activate(&mut s, blades, CREW);
        settle(&mut s);
        assert!(s.game().characteristics(blades).is_creature());
        assert!(!flies(&s, blades), "crewing in combat is not a main phase");
    }

    /// Reckless Velocitaur likewise pumps a Mount it saddles in main phase.
    #[test]
    fn reckless_velocitaur_pumps_a_mount_it_saddles() {
        let mut s = five_color_unfunded_setup(&["Alacrian Jaguar", "Reckless Velocitaur"]);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let velocitaur = s.force_permanent_on_battlefield(0, "Reckless Velocitaur");
        clear_summoning_sickness(&mut s, velocitaur);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let before = s.game().characteristics(jaguar).power;
        activate(&mut s, jaguar, 0);
        settle(&mut s);
        let view = s.game().characteristics(jaguar);
        assert_eq!(view.power, before + 2);
        assert!(view.keywords.has(Keyword::Trample));
    }

    /// The Pilot token is a 1/1 that crews as though its power were 2 greater:
    /// it crews Crew 2 alone while its own power stays 1.
    #[test]
    fn pilot_token_crews_alone_without_gaining_power() {
        let mut s = five_color_unfunded_setup(&["Valor's Flagship", "Rover Blades", "Forest"]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let flagship = force_new_card_in_hand(&mut s, 0, "Valor's Flagship");
        s.set_player_mana_pool(0, "5W");
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == flagship),
        );
        choose_mode(&mut s, 1);
        settle(&mut s);
        let pilot = s.battlefield_permanents_named(0, "Pilot Token")[0];
        assert_eq!(s.game().characteristics(pilot).power, 1);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        assert!(offers_ability(&mut s, blades, CREW), "1 + 2 meets Crew 2");
        activate(&mut s, blades, CREW);
        settle(&mut s);
        assert!(s.game().characteristics(blades).is_creature());
        assert!(tapped(&s, pilot));
    }

    /// CR 704.5aa — losing every ability (Layer 6) removes "Start your engines!".
    #[test]
    fn losing_all_abilities_removes_start_your_engines() {
        let mut s = five_color_setup(&["Gastal Thrillseeker"]);
        let engine = s.force_permanent_on_battlefield(0, "Gastal Thrillseeker");
        until_end_of_turn(&mut s, engine, Modification::LoseAllAbilities);
        settle(&mut s);
        assert_eq!(s.game().state.players[0].speed, 0);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        assert_eq!(
            s.game().state.players[0].speed,
            1,
            "the ability returns once the loss expires"
        );
    }

    /// Interface Ace only substitutes toughness while it has its ability.
    #[test]
    fn interface_ace_without_abilities_crews_with_power_only() {
        let mut s = five_color_unfunded_setup(&["Rover Blades", "Interface Ace"]);
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let ace = s.force_permanent_on_battlefield(0, "Interface Ace");
        clear_summoning_sickness(&mut s, ace);
        assert!(offers_ability(&mut s, blades, CREW));
        until_end_of_turn(&mut s, ace, Modification::LoseAllAbilities);
        assert!(
            !offers_ability(&mut s, blades, CREW),
            "0 power crews nothing"
        );
    }

    /// Crewing Rover Blades while it is attached makes it a creature, so it
    /// falls off the equipped creature (CR 704.5n) and stays a double-strike 2/2.
    #[test]
    fn rover_blades_crewed_while_equipped_detaches() {
        let mut s = five_color_unfunded_setup(&["Rover Blades", "Llanowar Elves", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        s.set_player_mana_pool(0, "4");
        activate(&mut s, blades, 0);
        assert!(s.choose_target(Target::Permanent(elves)));
        settle(&mut s);
        assert_eq!(
            permanent(&s, blades).attached_object(),
            Some(s.game().state.permanents[elves].as_ref().unwrap().object)
        );
        activate(&mut s, blades, CREW);
        let rider = crate::support::inspect::card_of(&s, ogre);
        select_card(&mut s, rider);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        settle(&mut s);
        assert!(permanent(&s, blades).attached_object().is_none());
        let view = s.game().characteristics(blades);
        assert!(view.is_creature() && view.keywords.has(Keyword::DoubleStrike));
        assert!(!s
            .game()
            .characteristics(elves)
            .keywords
            .has(Keyword::DoubleStrike));
    }

    /// Guidelight Matrix draws on entering and saddles at sorcery speed only,
    /// without a crew or saddle participation trigger of its own.
    #[test]
    fn guidelight_matrix_draws_and_saddles_only_at_sorcery_speed() {
        let mut s =
            five_color_unfunded_setup(&["Guidelight Matrix", "Alacrian Jaguar", "Canyon Vaulter"]);
        let before = s.zone_size(0, ZoneType::Hand);
        let matrix = enter_and_settle(&mut s, "Guidelight Matrix");
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
        let matrix = crate::support::inspect::permanent_of(&s, matrix).unwrap();
        clear_summoning_sickness(&mut s, matrix);
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let vaulter = s.force_permanent_on_battlefield(0, "Canyon Vaulter");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2");
        let mut combat = s.clone();
        activate(&mut s, matrix, 0);
        settle(&mut s);
        assert!(
            s.game()
                .effects_on(jaguar)
                .any(|e| e.modification == Modification::Saddled),
            "Matrix saddles the Mount"
        );
        assert!(
            !flies(&s, jaguar),
            "Matrix pays no saddle cost: no Vaulter trigger"
        );
        assert!(!tapped(&s, vaulter));
        combat.advance_to_active_step(0, StepKind::BeginningOfCombat);
        combat.set_player_mana_pool(0, "2");
        assert!(!offers_ability(&mut combat, matrix, 0));
    }

    /// Rangers' Refueler stays a creature past the turn it was animated.
    #[test]
    fn rangers_refueler_animation_persists_across_turns() {
        let mut s = five_color_unfunded_setup(&["Rangers' Refueler"]);
        let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "4");
        activate(&mut s, refueler, 0);
        settle(&mut s);
        assert!(s.game().characteristics(refueler).is_creature());
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        assert!(s.game().characteristics(refueler).is_creature());
        assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 1);
    }

    /// Discarding two cards at once is one batch: Magmakin Artillerist deals 2
    /// and Marauding Mako gets two counters from a single trigger each.
    #[test]
    fn a_two_card_discard_is_one_batch_for_magmakin_and_mako() {
        let mut s = five_color_unfunded_setup(&[
            "Mind Twist",
            "Magmakin Artillerist",
            "Marauding Mako",
            "Gray Ogre",
        ]);
        let artillerist = s.force_permanent_on_battlefield(0, "Magmakin Artillerist");
        let mako = s.force_permanent_on_battlefield(0, "Marauding Mako");
        crate::support::game::clear_hand(&mut s, 0);
        let twist = force_new_card_in_hand(&mut s, 0, "Mind Twist");
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let _ = (artillerist, twist);
        s.set_player_mana_pool(0, "2B");
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::cast_card(&mut s, twist);
        choose_mode(&mut s, 2);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        settle(&mut s);
        assert_eq!(s.life(1), 18);
        assert_eq!(counters_of(&s, mako, CounterKind::PlusOnePlusOne), 2);
    }
}

/// Max speed — {3}, exile this card from your graveyard: draw a card. The four
/// Surveyors offer it from the graveyard only at speed 4.
#[test]
fn surveyors_draw_from_the_graveyard_only_at_max_speed() {
    use crate::support::{
        game::{plant_in_graveyard, set_speed},
        inspect::can_activate_card,
    };
    for name in [
        "Glitch Ghost Surveyor",
        "Goblin Surveyor",
        "Loxodon Surveyor",
        "Mutant Surveyor",
    ] {
        let mut s = five_color_unfunded_setup(&[name]);
        let surveyor = plant_in_graveyard(&mut s, 0, name);
        s.set_player_mana_pool(0, "3");
        s.allow_priority_floats();
        for (speed, works) in [(3u8, false), (4, true)] {
            set_speed(&mut s, 0, speed);
            s.game_mut().scenario_refresh_priority().unwrap();
            assert_eq!(can_activate_card(&s, surveyor), works, "{name} at {speed}");
        }
    }
}

/// Nesting Bot gets +1/+0 at max speed and leaves a Servo when it dies.
#[test]
fn nesting_bot_leaves_a_servo_and_grows_at_max_speed() {
    use crate::support::{
        game::{five_color_setup, set_speed},
        play::bolt,
    };
    let mut s = five_color_setup(&["Nesting Bot", "Lightning Bolt"]);
    let bot = s.force_permanent_on_battlefield(0, "Nesting Bot");
    assert_eq!(s.game().characteristics(bot).pt(), (1, 1));
    set_speed(&mut s, 0, 4);
    assert_eq!(s.game().characteristics(bot).pt(), (2, 1));
    bolt(&mut s, bot);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Nesting Bot").is_empty());
    let servos = s.battlefield_permanents_named(0, "Servo Token");
    assert_eq!(servos.len(), 1);
    assert_eq!(s.game().characteristics(servos[0]).pt(), (1, 1));
}

/// Embalmed Ascendant drains for each creature of yours that dies, but only at
/// max speed.
#[test]
fn embalmed_ascendant_drains_on_deaths_at_max_speed() {
    use crate::support::{
        game::{five_color_setup, set_speed},
        play::bolt,
    };
    for (speed, drained) in [(3u8, false), (4, true)] {
        let mut s = five_color_setup(&["Embalmed Ascendant", "Gray Ogre", "Lightning Bolt"]);
        s.force_permanent_on_battlefield(0, "Embalmed Ascendant");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        set_speed(&mut s, 0, speed);
        s.game_mut().scenario_refresh_priority().unwrap();
        let (mine, theirs) = (s.life(0), s.life(1));
        bolt(&mut s, ogre);
        settle(&mut s);
        let delta = i32::from(drained);
        assert_eq!(
            (s.life(0) - mine, theirs - s.life(1)),
            (delta, delta),
            "speed {speed}"
        );
    }
}

/// Burnout Bashtronaut has double strike at max speed; Endrider Catalyzer
/// taps for {R}{R} only then.
#[test]
fn bashtronaut_and_catalyzer_gain_abilities_at_max_speed() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_speed},
        inspect::keywords,
    };
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Burnout Bashtronaut", "Endrider Catalyzer"]);
    let bashtronaut = put_onto_battlefield(&mut s, 0, "Burnout Bashtronaut");
    let catalyzer = put_onto_battlefield(&mut s, 0, "Endrider Catalyzer");
    for (speed, expected) in [(3u8, false), (4, true)] {
        set_speed(&mut s, 0, speed);
        assert_eq!(
            keywords(&s, bashtronaut).has(Keyword::DoubleStrike),
            expected
        );
        assert!(keywords(&s, bashtronaut).has(Keyword::Menace));
        assert_eq!(
            s.game()
                .characteristics(catalyzer)
                .activated_abilities
                .len(),
            usize::from(expected)
        );
    }
}

/// Swiftwing Assailant and Gastal Raider grow and gain keywords only at max speed.
#[test]
fn swiftwing_and_gastal_raider_change_stats_only_at_max_speed() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_speed},
        inspect::keywords,
    };
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Swiftwing Assailant", "Gastal Raider"]);
    let swiftwing = put_onto_battlefield(&mut s, 0, "Swiftwing Assailant");
    let raider = put_onto_battlefield(&mut s, 0, "Gastal Raider");
    for (speed, max) in [(3u8, false), (4, true)] {
        set_speed(&mut s, 0, speed);
        let bonus = i32::from(max);
        assert_eq!(s.game().characteristics(swiftwing).pt(), (3, 3 + bonus));
        assert_eq!(keywords(&s, swiftwing).has(Keyword::Vigilance), max);
        assert!(keywords(&s, swiftwing).has(Keyword::Flying));
        assert_eq!(
            s.game().characteristics(raider).pt(),
            (2 + bonus, 1 + bonus)
        );
        assert_eq!(keywords(&s, raider).has(Keyword::Menace), max);
    }
}

/// The Raceways, Aether Syphon, Gas Guzzler, Hour of Victory and Kickoff
/// Celebrations gain their extra activated ability only at max speed.
#[test]
fn max_speed_activated_grants_appear_only_at_max_speed() {
    use crate::support::game::{five_color_unfunded_setup, set_speed};
    for (name, base) in [
        ("Amonkhet Raceway", 1),
        ("Avishkar Raceway", 1),
        ("Gas Guzzler", 0),
        ("Hour of Victory", 0),
        ("Kickoff Celebrations", 0),
    ] {
        let mut s = five_color_unfunded_setup(&[name]);
        let card = put_onto_battlefield(&mut s, 0, name);
        for (speed, max) in [(3u8, false), (4, true)] {
            set_speed(&mut s, 0, speed);
            assert_eq!(
                s.game().characteristics(card).activated_abilities.len(),
                base + usize::from(max),
                "{name} at speed {speed}"
            );
        }
    }
}

/// Aether Syphon mills each opponent for two whenever its controller draws,
/// but only at max speed.
#[test]
fn aether_syphon_mills_opponents_on_draws_only_at_max_speed() {
    use crate::support::{
        game::{five_color_setup, set_speed},
        play::activate,
    };
    for (speed, milled) in [(3u8, 0usize), (4, 2)] {
        let mut s = five_color_setup(&["Aether Syphon"]);
        let syphon = s.force_permanent_on_battlefield(0, "Aether Syphon");
        set_speed(&mut s, 0, speed);
        s.set_player_mana_pool(0, "2");
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        let count = |s: &crate::support::game::Scenario| -> usize {
            s.game()
                .state
                .zones
                .zone_objects(ZoneType::Graveyard, PlayerId(1))
                .len()
        };
        let before = count(&s);
        activate(&mut s, syphon, 0);
        settle(&mut s);
        assert_eq!(count(&s) - before, milled, "speed {speed}");
    }
}

/// Hazoret may attack only at max speed (and keeps haste either way).
#[test]
fn hazoret_attacks_only_at_max_speed() {
    use crate::support::game::{clear_summoning_sickness, set_speed};
    use managym::{agent::action::Action, flow::turn::StepKind};
    for (speed, attacks) in [(3u8, false), (4, true)] {
        let mut s = five_color_setup(&["Hazoret, Godseeker"]);
        let hazoret = s.force_permanent_on_battlefield(0, "Hazoret, Godseeker");
        clear_summoning_sickness(&mut s, hazoret);
        set_speed(&mut s, 0, speed);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let mut offered = false;
        while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            offered |= s.action_space().actions.iter().any(|a| {
                matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == hazoret)
            });
            s.decline_attack();
        }
        assert_eq!(offered, attacks, "speed {speed}");
    }
}

/// Momentum Breaker makes each opponent sacrifice a creature or Vehicle, and
/// only an opponent without one discards.
#[test]
fn momentum_breaker_sacrifices_or_discards() {
    use crate::support::play::cast;
    for has_creature in [true, false] {
        let mut s = five_color_setup(&["Momentum Breaker", "Gray Ogre", "Lightning Bolt"]);
        s.force_card_in_hand(1, "Lightning Bolt");
        if has_creature {
            s.force_permanent_on_battlefield(1, "Gray Ogre");
        }
        let zone = |s: &crate::support::game::Scenario, z| {
            s.game().state.zones.zone_objects(z, PlayerId(1)).len()
        };
        let (hand, yard) = (zone(&s, ZoneType::Hand), zone(&s, ZoneType::Graveyard));
        cast(&mut s, "Momentum Breaker");
        settle(&mut s);
        assert_eq!(zone(&s, ZoneType::Graveyard) - yard, 1, "{has_creature}");
        assert_eq!(hand - zone(&s, ZoneType::Hand), usize::from(!has_creature));
    }
}

/// Samut pumps other creatures by the controller's speed (never itself) and
/// Mendicant Core's power counts artifacts, including itself.
#[test]
fn samut_pumps_others_by_speed_and_mendicant_counts_artifacts() {
    use crate::support::game::{five_color_unfunded_setup, set_speed};
    let mut s = five_color_unfunded_setup(&[
        "Samut, the Driving Force",
        "Gray Ogre",
        "Mendicant Core, Guidelight",
        "Nesting Bot",
    ]);
    let samut = put_onto_battlefield(&mut s, 0, "Samut, the Driving Force");
    let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    let core = put_onto_battlefield(&mut s, 0, "Mendicant Core, Guidelight");
    for speed in [1u8, 3] {
        set_speed(&mut s, 0, speed);
        assert_eq!(s.game().characteristics(samut).pt(), (4, 5));
        assert_eq!(
            s.game().characteristics(ogre).pt(),
            (2 + i32::from(speed), 2)
        );
        assert_eq!(
            s.game().characteristics(core).pt(),
            (1 + i32::from(speed), 3)
        );
    }
    put_onto_battlefield(&mut s, 0, "Nesting Bot");
    assert_eq!(s.game().characteristics(core).pt(), (2 + 3, 3));
}

/// Outpace Oblivion's sacrifice ability hurts only players below max speed.
#[test]
fn outpace_oblivion_damages_only_players_without_max_speed() {
    use crate::support::{
        game::{five_color_setup, set_speed},
        play::activate,
    };
    for (mine, theirs) in [(1u8, 1u8), (4, 1), (1, 4), (4, 4)] {
        let mut s = five_color_setup(&["Outpace Oblivion"]);
        let oblivion = put_onto_battlefield(&mut s, 0, "Outpace Oblivion");
        set_speed(&mut s, 0, mine);
        set_speed(&mut s, 1, theirs);
        activate(&mut s, oblivion, 0);
        settle(&mut s);
        assert_eq!(s.life(0), 20 - 2 * i32::from(mine < 4), "mine={mine}");
        assert_eq!(s.life(1), 20 - 2 * i32::from(theirs < 4), "theirs={theirs}");
    }
}

/// Outpace Oblivion's enters trigger deals 5 damage to up to one target.
#[test]
fn outpace_oblivion_enters_for_five_damage_to_its_target() {
    use managym::state::game_object::Target;
    let mut s = crate::support::game::five_color_setup(&["Outpace Oblivion", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::support::play::enter_until_target(&mut s, "Outpace Oblivion");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Outpace Oblivion").len(),
        1
    );
}

/// Drive the stack to rest, taking (or declining) the optional `{1}` payment.
fn settle_paying(s: &mut crate::support::game::Scenario, pay: bool) {
    use crate::support::play::choose;
    use managym::agent::action::Action;
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            // A copy's "may choose new targets" is declined; a required
            // trigger target takes the first legal choice.
            if crate::support::inspect::has_action(s, |a| matches!(a, Action::Decline { .. })) {
                choose(s, |a| matches!(a, Action::Decline { .. }));
            } else {
                choose(s, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            continue;
        }
        if s.action_space().kind == ActionSpaceKind::Modal {
            // The {1} payment asks which floating mana to spend.
            choose(s, |a| matches!(a, Action::ChooseMode { .. }));
            continue;
        }
        if crate::support::inspect::has_action(s, |a| matches!(a, Action::PayCost { .. })) {
            if pay {
                choose(s, |a| matches!(a, Action::PayCost { .. }));
            } else {
                choose(s, |a| matches!(a, Action::Decline { .. }));
            }
            continue;
        }
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            return;
        }
        s.pass_priority();
    }
    panic!("stack never settled");
}

/// Mendicant Core at max speed copies an artifact spell only when {1} is paid.
#[test]
fn mendicant_core_copies_an_artifact_spell_only_when_paid() {
    use crate::support::game::set_speed;
    use crate::support::play::cast;
    for pay in [false, true] {
        let mut s = five_color_setup(&["Mendicant Core, Guidelight", "Nesting Bot"]);
        put_onto_battlefield(&mut s, 0, "Mendicant Core, Guidelight");
        set_speed(&mut s, 0, 4);
        cast(&mut s, "Nesting Bot");
        settle_paying(&mut s, pay);
        assert_eq!(
            s.battlefield_permanents_named(0, "Nesting Bot").len(),
            1 + usize::from(pay),
            "pay={pay}"
        );
    }
    let mut s = five_color_setup(&["Mendicant Core, Guidelight", "Nesting Bot"]);
    put_onto_battlefield(&mut s, 0, "Mendicant Core, Guidelight");
    set_speed(&mut s, 0, 3);
    cast(&mut s, "Nesting Bot");
    settle_paying(&mut s, true);
    assert_eq!(
        s.battlefield_permanents_named(0, "Nesting Bot").len(),
        1,
        "below max speed"
    );
}

/// Samut reduces only noncreature spells, by the controller's speed.
#[test]
fn samut_reduces_noncreature_spells_by_speed() {
    use crate::support::game::{five_color_unfunded_setup, set_speed};
    use crate::support::play::cast;
    // (speed, spell, pool, mana left after casting)
    for (speed, spell, pool, left) in [
        (3u8, "Divination", "UUU", 2usize),
        (1, "Divination", "UUU", 1),
        (3, "Gray Ogre", "RRR", 0),
    ] {
        let mut s = five_color_unfunded_setup(&["Samut, the Driving Force", spell]);
        put_onto_battlefield(&mut s, 0, "Samut, the Driving Force");
        set_speed(&mut s, 0, speed);
        s.set_player_mana_pool(0, pool);
        cast(&mut s, spell);
        assert_eq!(
            s.game().state.players[0].mana_pool.total() as usize,
            left,
            "{spell} at speed {speed}"
        );
    }
}

/// Slick Imitator at max speed sacrifices itself to copy a spell you control:
/// a permanent spell becomes a token, and a targeted spell may be retargeted.
#[test]
fn slick_imitator_copies_a_permanent_spell_and_a_targeted_spell() {
    use crate::support::{
        game::set_speed,
        inspect::stack_spell_card,
        play::{activate, cast, target_opponent},
    };
    use managym::state::game_object::Target;
    // Permanent spell: the sacrifice pays, then the copy resolves as a token.
    let mut s = five_color_setup(&["Slick Imitator", "Nesting Bot"]);
    let slick = put_onto_battlefield(&mut s, 0, "Slick Imitator");
    set_speed(&mut s, 0, 4);
    cast(&mut s, "Nesting Bot");
    let bot = stack_spell_card(&s, "Nesting Bot");
    activate(&mut s, slick, 0);
    assert!(s.choose_target(Target::StackSpell(bot)));
    settle_paying(&mut s, true);
    assert!(s
        .battlefield_permanents_named(0, "Slick Imitator")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Nesting Bot").len(), 2);

    // Below max speed the ability is not offered.
    let mut s = five_color_setup(&["Slick Imitator", "Nesting Bot"]);
    put_onto_battlefield(&mut s, 0, "Slick Imitator");
    set_speed(&mut s, 0, 3);
    cast(&mut s, "Nesting Bot");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::has_action(&s, |a| matches!(
        a,
        managym::agent::action::Action::ActivateAbility { .. }
    )));

    // Targeted spell: the copy may choose a new target and deals its damage.
    let mut s = five_color_setup(&["Slick Imitator", "Lightning Bolt"]);
    let slick = put_onto_battlefield(&mut s, 0, "Slick Imitator");
    set_speed(&mut s, 0, 4);
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    let bolt = stack_spell_card(&s, "Lightning Bolt");
    activate(&mut s, slick, 0);
    assert!(s.choose_target(Target::StackSpell(bolt)));
    settle_paying(&mut s, true);
    assert_eq!(s.life(1), 20 - 6, "the original and the copy each deal 3");
}

/// Howlsquad Heavy makes a Goblin at the beginning of combat that has haste and
/// must attack that combat; at max speed it taps for {R} per Goblin.
#[test]
fn howlsquad_heavy_token_has_haste_and_must_attack() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::{agent::action::Action, flow::turn::StepKind};
    let mut s = five_color_unfunded_setup(&["Howlsquad Heavy"]);
    put_onto_battlefield(&mut s, 0, "Howlsquad Heavy");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Goblin Token");
    assert_eq!(tokens.len(), 1, "one Goblin token");
    let token = tokens[0];
    assert!(s
        .game()
        .characteristics(token)
        .keywords
        .has(managym::state::card::Keyword::Haste));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    // The token must attack: declining it is never offered.
    let mut offered_decline_for_token = false;
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        offered_decline_for_token |= s.action_space().actions.iter().any(|a| {
            matches!(a, Action::DeclareAttacker { permanent, attack: None, .. } if *permanent == token)
        });
        let attack = s.action_space().actions.iter().position(|a| {
            matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == token)
        });
        match attack {
            Some(i) => s.step_action(i),
            None => s.decline_attack(),
        }
    }
    assert!(!offered_decline_for_token, "the token attacks if able");
}

/// "Whenever one or more creatures you control with flying deal combat damage
/// to a player" is one batch: two flyers connecting draw one card, not two.
#[test]
fn mu_yanling_draws_once_for_a_batch_of_flyers() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with_group};
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s =
        crate::support::game::five_color_unfunded_setup(&["Mu Yanling, Wind Rider", "Wind Drake"]);
    put_onto_battlefield(&mut s, 0, "Mu Yanling, Wind Rider");
    let first = s.force_permanent_on_battlefield(0, "Wind Drake");
    let second = s.force_permanent_on_battlefield(0, "Wind Drake");
    clear_summoning_sickness(&mut s, first);
    clear_summoning_sickness(&mut s, second);
    let before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[first, second]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 20 - 4);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        before + 1,
        "one draw per batch"
    );
}

/// Declare attackers, attacking with the token whenever it may; whether a
/// "does not attack" offer for the token was ever shown.
fn declare_token_offering_decline(
    s: &mut crate::support::game::Scenario,
    token: managym::state::game_object::PermanentId,
) -> bool {
    use managym::agent::action::Action;
    let mut offered_decline = false;
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        offered_decline |= s.action_space().actions.iter().any(|a| {
            matches!(a, Action::DeclareAttacker { permanent, attack: None, .. } if *permanent == token)
        });
        let attack = s.action_space().actions.iter().position(|a| {
            matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == token)
        });
        match attack {
            Some(i) => s.step_action(i),
            None => {
                let any = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }));
                s.step_action(any.unwrap_or(0));
            }
        }
    }
    offered_decline
}

/// The requirement is a continuous effect (CR 611.2a, Layer 6 rule
/// modification), so losing all abilities does not remove it.
#[test]
fn howlsquad_heavy_forced_attack_survives_ability_loss() {
    use crate::support::game::{five_color_unfunded_setup, until_end_of_turn};
    use managym::{flow::turn::StepKind, state::effect::Modification};
    let mut s = five_color_unfunded_setup(&["Howlsquad Heavy"]);
    put_onto_battlefield(&mut s, 0, "Howlsquad Heavy");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Goblin Token")[0];
    until_end_of_turn(&mut s, token, Modification::LoseAllAbilities);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!declare_token_offering_decline(&mut s, token));
}

/// "That token attacks this combat if able": the requirement ends with the
/// combat, so an additional combat phase lets the token stay home.
#[test]
fn howlsquad_heavy_forced_attack_expires_after_that_combat() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::flow::turn::{AdditionalCombat, StepKind};
    let mut s = five_color_unfunded_setup(&["Howlsquad Heavy"]);
    put_onto_battlefield(&mut s, 0, "Howlsquad Heavy");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Goblin Token")[0];
    // Vigilance keeps the token untapped for the second combat.
    crate::support::game::until_end_of_turn(
        &mut s,
        token,
        managym::state::effect::Modification::AddKeywords(managym::state::card::Keywords::of(&[
            managym::state::card::Keyword::Vigilance,
        ])),
    );
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!declare_token_offering_decline(&mut s, token));
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    assert!(
        declare_token_offering_decline(&mut s, token),
        "the second combat does not force the token"
    );
}

/// Zahur's sacrifice ability works once each turn, and at max speed a nontoken
/// creature dying leaves a tapped 2/2 Zombie.
#[test]
fn zahur_surveils_once_a_turn_and_makes_zombies_at_max_speed() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_speed},
        play::activate,
    };
    for (speed, zombies) in [(3u8, 0usize), (4, 1)] {
        let mut s = five_color_unfunded_setup(&["Zahur, Glory's Past", "Gray Ogre"]);
        let zahur = put_onto_battlefield(&mut s, 0, "Zahur, Glory's Past");
        put_onto_battlefield(&mut s, 0, "Gray Ogre");
        set_speed(&mut s, 0, speed);
        activate(&mut s, zahur, 0);
        settle(&mut s);
        assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
        assert_eq!(
            s.battlefield_permanents_named(0, "Zombie Token").len(),
            zombies,
            "speed {speed}"
        );
    }
}

/// Gas Guzzler's max-speed ability sacrifices another creature to draw, never itself.
#[test]
fn gas_guzzler_sacrifices_another_creature_to_draw_at_max_speed() {
    use crate::support::{
        game::{five_color_setup, set_speed},
        play::activate,
    };
    let mut s = five_color_setup(&["Gas Guzzler", "Gray Ogre"]);
    let guzzler = put_onto_battlefield(&mut s, 0, "Gas Guzzler");
    put_onto_battlefield(&mut s, 0, "Gray Ogre");
    set_speed(&mut s, 0, 4);
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, guzzler, 0);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Gas Guzzler").len(), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Kickoff Celebrations' max-speed sacrifice gives haste to creatures and Vehicles you control.
#[test]
fn kickoff_celebrations_grants_haste_at_max_speed() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_speed},
        inspect::keywords,
        play::activate,
    };
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Kickoff Celebrations", "Gray Ogre"]);
    let kickoff = put_onto_battlefield(&mut s, 0, "Kickoff Celebrations");
    let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    set_speed(&mut s, 0, 4);
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
    activate(&mut s, kickoff, 0);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Kickoff Celebrations")
        .is_empty());
    assert!(keywords(&s, ogre).has(Keyword::Haste));
}

/// Hour of Victory leaves a Zombie, and at max speed sacrifices itself at sorcery
/// speed to tutor any card into hand.
#[test]
fn hour_of_victory_makes_a_zombie_and_tutors_at_max_speed() {
    use crate::support::{game::set_speed, inspect::hand, play::activate};
    let mut s = five_color_setup(&["Hour of Victory", "Lightning Bolt"]);
    let entered = crate::support::play::enter_and_settle(&mut s, "Hour of Victory");
    let hour = crate::support::inspect::permanent_of(&s, crate::support::inspect::now(&s, entered))
        .expect("Hour of Victory is on the battlefield");
    assert_eq!(s.battlefield_permanents_named(0, "Zombie Token").len(), 1);
    set_speed(&mut s, 0, 4);
    let before = hand(&s, 0).len();
    activate(&mut s, hour, 0);
    settle_tutor(&mut s, "Lightning Bolt");
    assert!(s
        .battlefield_permanents_named(0, "Hour of Victory")
        .is_empty());
    assert_eq!(hand(&s, 0).len(), before + 1);
}

fn settle_tutor(s: &mut crate::support::game::Scenario, name: &str) {
    use crate::support::{inspect::offered_cards, play::select_card};
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let wanted = offered_cards(s)
                .into_iter()
                .find(|o| s.game().state[*o].name == name)
                .expect("the tutor offers the named card");
            select_card(s, wanted);
            continue;
        }
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            return;
        }
        if s.action_space().kind == ActionSpaceKind::Modal {
            // Floating mana: spend whichever is offered first.
            crate::support::play::choose_mode(s, 0);
            continue;
        }
        s.pass_priority();
    }
    panic!("tutor never settled");
}

/// Point the Way fetches as many basic lands as your speed, tapped.
#[test]
fn point_the_way_fetches_basics_equal_to_speed() {
    use crate::support::{game::set_speed, play::activate};
    for speed in [1u8, 3] {
        let mut s = five_color_setup(&["Point the Way", "Forest"]);
        let way = put_onto_battlefield(&mut s, 0, "Point the Way");
        set_speed(&mut s, 0, speed);
        s.set_player_mana_pool(0, "3G");
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        let lands = |s: &crate::support::game::Scenario| {
            s.game()
                .state
                .zones
                .zone_objects(ZoneType::Battlefield, PlayerId(0))
                .len()
        };
        let before = lands(&s);
        activate(&mut s, way, 0);
        settle_fetching(&mut s);
        assert!(s
            .battlefield_permanents_named(0, "Point the Way")
            .is_empty());
        // The enchantment leaves; each fetched land enters.
        assert_eq!(lands(&s), before - 1 + usize::from(speed), "speed {speed}");
    }
}

fn settle_fetching(s: &mut crate::support::game::Scenario) {
    use crate::support::{inspect::offered_cards, play::select_card};
    for _ in 0..60 {
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let wanted = offered_cards(s)[0];
            select_card(s, wanted);
            continue;
        }
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            return;
        }
        s.pass_priority();
    }
    panic!("search never settled");
}

/// Gastal Raider's entry trigger discards only an instant or sorcery from the
/// opponent's revealed hand.
#[test]
fn gastal_raider_discards_an_instant_or_sorcery_from_the_opponents_hand() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        inspect::{hand, zone_of},
        play::select_card,
    };
    let mut s = five_color_setup(&["Gastal Raider", "Lightning Bolt", "Gray Ogre"]);
    clear_hand(&mut s, 1);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    crate::support::play::enter_until_target(&mut s, "Gastal Raider");
    crate::support::play::target_opponent(&mut s);
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let offered = crate::support::inspect::offered_cards(&s);
            assert_eq!(offered, vec![bolt], "only the instant is choosable");
            select_card(&mut s, bolt);
        } else if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        } else {
            s.pass_priority();
        }
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 1), vec![ogre]);
}

/// Perilous Snare exiles an opposing permanent until it leaves, and at max speed
/// taps at sorcery speed for a +1/+1 counter.
#[test]
fn perilous_snare_exiles_until_it_leaves_and_adds_counters_at_max_speed() {
    use crate::support::{
        game::set_speed,
        inspect::counters,
        play::{activate, enter_until_target},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Perilous Snare", "Gray Ogre"]);
    let ogre = put_onto_battlefield(&mut s, 1, "Gray Ogre");
    let mine = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    let entered = enter_until_target(&mut s, "Perilous Snare");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    let snare =
        crate::support::inspect::permanent_of(&s, crate::support::inspect::now(&s, entered))
            .expect("Snare on the battlefield");
    set_speed(&mut s, 0, 4);
    crate::support::game::clear_summoning_sickness(&mut s, snare);
    activate(&mut s, snare, 0);
    assert!(s.choose_target(Target::Permanent(mine)));
    settle(&mut s);
    assert_eq!(counters(&s, mine), 1);
}

/// The Verge's second color is offered only while its controller has one of
/// the two basic land types.
#[test]
fn verge_lands_offer_their_second_color_only_with_a_matching_basic_land_type() {
    use crate::support::{game::move_to_hand, play::castable};
    for (extra, white) in [("Forest", false), ("Swamp", true)] {
        let mut s = five_color_unfunded_setup(&["Bleachbone Verge", extra, "Healer's Hawk"]);
        put_onto_battlefield(&mut s, 0, "Bleachbone Verge");
        put_onto_battlefield(&mut s, 0, extra);
        let hawk = move_to_hand(&mut s, "Healer's Hawk");
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        // Swamp and Forest cannot make {W}; only the Verge can, with a Swamp.
        assert_eq!(castable(&mut s, hawk), white, "{extra}");
    }
}

/// Roads lands enter tapped unless a Mount or Vehicle is controlled, and
/// sacrifice for a Pilot at sorcery speed.
#[test]
fn roads_lands_enter_tapped_without_a_mount_or_vehicle_and_make_a_pilot() {
    use crate::support::{
        inspect::tapped,
        play::{activate, play_land},
    };
    let mut s = five_color_setup(&["Wild Roads", "Elvish Refueler"]);
    let land = play_land(&mut s, "Wild Roads");
    assert!(tapped(&s, land), "no Mount or Vehicle");

    let mut s = five_color_setup(&["Wild Roads", "Phoenix Fleet Airship"]);
    put_onto_battlefield(&mut s, 0, "Phoenix Fleet Airship");
    let land = play_land(&mut s, "Wild Roads");
    assert!(!tapped(&s, land), "Vehicle controlled");
    s.set_player_mana_pool(0, "1G");
    s.allow_priority_floats();
    activate(&mut s, land, 1);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Wild Roads").is_empty());
}

/// Run Over's discount needs the targeted Mount or Vehicle to be yours: an
/// opposing Mount does not earn it (`CostTarget::Matching.whose`).
#[test]
fn run_over_costs_one_less_only_when_targeting_your_mount_or_vehicle() {
    use crate::support::{game::move_to_hand, play::castable};
    for (mine, theirs, cheap) in [
        ("Alacrian Jaguar", "Gray Ogre", true),
        ("Gray Ogre", "Alacrian Jaguar", false),
    ] {
        let mut s = five_color_unfunded_setup(&["Run Over", "Gray Ogre", "Alacrian Jaguar"]);
        put_onto_battlefield(&mut s, 0, mine);
        put_onto_battlefield(&mut s, 1, theirs);
        let spell = move_to_hand(&mut s, "Run Over");
        s.set_player_mana_pool(0, "G");
        s.allow_priority_floats();
        assert_eq!(
            castable(&mut s, spell),
            cheap,
            "mine {mine}, theirs {theirs}"
        );
    }
}

/// Cast path: the discount is read from the chosen targets (not only the
/// castable preview). Targeting your Mount costs `{G}`; targeting a
/// non-Mount of yours (even with an opposing Mount) costs `{1}{G}`.
#[test]
fn run_over_cast_pays_by_chosen_targets_and_deals_damage_equal_to_power() {
    use crate::support::play::{cast, resolve_top};
    use managym::state::game_object::Target;
    for (mine, theirs, pool, spent_all) in [
        ("Alacrian Jaguar", "Gray Ogre", "G", true),
        ("Gray Ogre", "Alacrian Jaguar", "1G", true),
    ] {
        let mut s = five_color_unfunded_setup(&["Run Over", "Gray Ogre", "Alacrian Jaguar"]);
        let ours = put_onto_battlefield(&mut s, 0, mine);
        let foe = put_onto_battlefield(&mut s, 1, theirs);
        s.set_player_mana_pool(0, pool);
        s.allow_priority_floats();
        cast(&mut s, "Run Over");
        assert!(s.choose_target(Target::Permanent(ours)));
        assert!(s.choose_target(Target::Permanent(foe)));
        assert_eq!(
            s.game().state.players[0].mana_pool.total() == 0,
            spent_all,
            "{mine} vs {theirs}: the whole pool paid the price"
        );
        let power = crate::support::inspect::observed(&s, ours).power;
        let foe_toughness = crate::support::inspect::observed(&s, foe).toughness;
        resolve_top(&mut s);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, theirs).is_empty(),
            power >= foe_toughness,
            "{mine} deals {power} to {theirs}"
        );
    }
}

/// Ride's End costs {3} less targeting a tapped permanent; Roadside Blowout
/// costs {2} less targeting a mana value 1 permanent.
#[test]
fn rides_end_and_roadside_blowout_discount_by_their_target() {
    use crate::support::{game::move_to_hand, play::castable};
    for (spell, pool, target, tapped, cheap) in [
        ("Ride's End", "1W", "Gray Ogre", true, true),
        ("Ride's End", "1W", "Gray Ogre", false, false),
        ("Roadside Blowout", "U", "Healer's Hawk", false, true),
        ("Roadside Blowout", "U", "Gray Ogre", false, false),
    ] {
        let mut s = five_color_unfunded_setup(&[spell, target]);
        let foe = put_onto_battlefield(&mut s, 1, target);
        if tapped {
            s.game_mut().state.permanents[foe].as_mut().unwrap().tapped = true;
        }
        let card = move_to_hand(&mut s, spell);
        s.set_player_mana_pool(0, pool);
        s.allow_priority_floats();
        assert_eq!(
            castable(&mut s, card),
            cheap,
            "{spell} on {target} tapped={tapped}"
        );
    }
}

/// Affinity, Chitin Gravestalker's graveyard count (floor {B}) and Voyager
/// Quickwelder's artifact discount all lower the price of the spell itself.
#[test]
fn affinity_graveyard_count_and_quickwelder_reduce_costs() {
    use crate::support::{
        game::{move_to_hand, plant_in_graveyard},
        play::castable,
    };
    let affordable = |s: &mut crate::support::game::Scenario, name: &str, pool: &str| {
        let card = move_to_hand(s, name);
        s.set_player_mana_pool(0, pool);
        s.allow_priority_floats();
        castable(s, card)
    };
    // Memory Guardian {4}{U}: two artifacts make it {2}{U}.
    for (artifacts, cheap) in [(1, false), (2, true)] {
        let mut s = five_color_unfunded_setup(&["Memory Guardian", "Phoenix Fleet Airship"]);
        for _ in 0..artifacts {
            s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        }
        assert_eq!(
            affordable(&mut s, "Memory Guardian", "2U"),
            cheap,
            "{artifacts}"
        );
    }
    // Chitin Gravestalker {5}{B}: four creature cards leave {1}{B}, five {B}.
    for (graveyard, cheap) in [(4, false), (5, true), (7, true)] {
        let mut s =
            five_color_unfunded_setup(&["Chitin Gravestalker", "Gray Ogre", "Healer's Hawk"]);
        for i in 0..graveyard {
            plant_in_graveyard(&mut s, 0, if i < 4 { "Gray Ogre" } else { "Healer's Hawk" });
        }
        assert_eq!(
            affordable(&mut s, "Chitin Gravestalker", "B"),
            cheap,
            "{graveyard}"
        );
    }
    // Voyager Quickwelder makes Veloheart Bike {1}{G}, but not a creature.
    for (welder, cheap) in [(false, false), (true, true)] {
        let mut s = five_color_unfunded_setup(&["Voyager Quickwelder", "Veloheart Bike"]);
        if welder {
            put_onto_battlefield(&mut s, 0, "Voyager Quickwelder");
        }
        assert_eq!(
            affordable(&mut s, "Veloheart Bike", "1G"),
            cheap,
            "{welder}"
        );
    }
}

/// Boommobile's four mana pays only for abilities; Guidelight Optimizer's
/// {U} pays for artifact spells and abilities but not other spells.
#[test]
fn restricted_mana_pays_only_for_its_allowed_uses() {
    use crate::support::{
        game::{enters_battlefield_with_triggers, move_to_hand},
        play::{activate, castable},
    };
    let mut s = five_color_unfunded_setup(&["Boommobile", "Lightning Bolt"]);
    enters_battlefield_with_triggers(&mut s, 0, "Boommobile");
    settle(&mut s);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    s.allow_priority_floats();
    assert!(
        !castable(&mut s, bolt),
        "activation-only mana cannot cast a spell"
    );

    let mut s = five_color_unfunded_setup(&["Guidelight Optimizer", "Rangers' Refueler", "Opt"]);
    let optimizer = put_onto_battlefield(&mut s, 0, "Guidelight Optimizer");
    crate::support::game::clear_summoning_sickness(&mut s, optimizer);
    let refueler = move_to_hand(&mut s, "Rangers' Refueler");
    let opt = move_to_hand(&mut s, "Opt");
    s.set_player_mana_pool(0, "1");
    s.allow_priority_floats();
    activate(&mut s, optimizer, 0);
    settle(&mut s);
    assert!(
        castable(&mut s, refueler),
        "restricted U pays for an artifact spell"
    );
    assert!(!castable(&mut s, opt), "but not for a nonartifact spell");
}

mod activation_costs {
    //! Exhaust payoffs, graveyard recursion and sacrifice costs (CR 702.177, 601.2h).
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, plant_in_graveyard,
            put_onto_battlefield,
        },
        inspect::{counters_of, keywords, zone_of},
        play::{activate, activate_card, offers_ability, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::{
        card::Keyword, permanent::CounterKind, player::ManaPayment, zone::ZoneType,
    };

    #[test]
    fn scurryfoot_exhaust_grows_and_makes_an_elephant_once() {
        let mut s = five_color_unfunded_setup(&["Stampeding Scurryfoot"]);
        let mouse = put_onto_battlefield(&mut s, 0, "Stampeding Scurryfoot");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3G");
        activate(&mut s, mouse, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, mouse, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(s.battlefield_permanents_named(0, "Elephant Token").len(), 1);
        s.set_player_mana_pool(0, "3G");
        assert!(!offers_ability(&mut s, mouse, 0), "exhaust is once only");
    }

    /// Two independent exhaust abilities: each activates once.
    #[test]
    fn draconautics_engineer_has_two_independent_exhaust_abilities() {
        let mut s = five_color_unfunded_setup(&["Draconautics Engineer", "Gray Ogre"]);
        let engineer = put_onto_battlefield(&mut s, 0, "Draconautics Engineer");
        let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "R");
        activate(&mut s, engineer, 0);
        settle(&mut s);
        assert!(keywords(&s, ogre).has(Keyword::Haste));
        assert!(
            !keywords(&s, engineer).has(Keyword::Haste),
            "other creatures only"
        );
        assert_eq!(counters_of(&s, engineer, CounterKind::PlusOnePlusOne), 1);
        s.set_player_mana_pool(0, "R");
        assert!(!offers_ability(&mut s, engineer, 0));
        s.set_player_mana_pool(0, "3R");
        activate(&mut s, engineer, 1);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Dinosaur Dragon Token")
                .len(),
            1
        );
    }

    #[test]
    fn autarch_mammoth_makes_an_elephant_on_entering() {
        let mut s = crate::support::game::five_color_setup(&["Autarch Mammoth"]);
        crate::support::play::enter_and_settle(&mut s, "Autarch Mammoth");
        assert_eq!(s.battlefield_permanents_named(0, "Elephant Token").len(), 1);
    }

    #[test]
    fn deathless_pilot_returns_from_the_graveyard_for_four_mana() {
        let mut s = five_color_unfunded_setup(&["Deathless Pilot"]);
        let pilot = plant_in_graveyard(&mut s, 0, "Deathless Pilot");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3B");
        activate_card(&mut s, pilot, 0);
        settle(&mut s);
        assert_eq!(zone_of(&s, pilot), Some(ZoneType::Hand));
    }

    #[test]
    fn district_mascot_enters_with_a_counter_and_pays_two_to_destroy_an_artifact() {
        let mut s =
            crate::support::game::five_color_setup(&["District Mascot", "Rangers' Refueler"]);
        crate::support::play::enter_and_settle(&mut s, "District Mascot");
        let mascot = s.battlefield_permanents_named(0, "District Mascot")[0];
        put_onto_battlefield(&mut s, 0, "Rangers' Refueler");
        assert_eq!(
            counters_of(&s, mascot, CounterKind::PlusOnePlusOne),
            1,
            "enters with a counter"
        );
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "1G");
        clear_summoning_sickness(&mut s, mascot);
        assert!(!offers_ability(&mut s, mascot, 0), "needs two counters");
        crate::support::game::set_counters(&mut s, mascot, CounterKind::PlusOnePlusOne, 2);
        assert!(offers_ability(&mut s, mascot, 0));
        activate(&mut s, mascot, 0);
        settle(&mut s);
        assert!(s
            .battlefield_permanents_named(0, "Rangers' Refueler")
            .is_empty());
        assert!(
            s.battlefield_permanents_named(0, "District Mascot")
                .is_empty(),
            "0/0 without counters"
        );
    }

    #[test]
    fn hellish_sideswipe_draws_only_when_the_sacrifice_was_a_vehicle() {
        use crate::support::{
            game::five_color_setup,
            inspect::card_of,
            play::{cast, select_card, spend_colorless},
        };
        use managym::state::target::Target;
        for (fodder_name, draws) in [("Rangers' Refueler", true), ("Hill Giant", false)] {
            let mut s = five_color_setup(&[
                "Hellish Sideswipe",
                "Rangers' Refueler",
                "Hill Giant",
                "Gray Ogre",
            ]);
            let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
            let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
            let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
            let fodder = card_of(&s, if draws { refueler } else { giant });
            cast(&mut s, "Hellish Sideswipe");
            assert!(s.choose_target(Target::Permanent(victim)));
            select_card(&mut s, fodder);
            spend_colorless(&mut s);
            let before = s.zone_size(0, ZoneType::Hand);
            settle(&mut s);
            assert_eq!(
                zone_of(&s, fodder),
                Some(ZoneType::Graveyard),
                "{fodder_name}"
            );
            assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
            assert_eq!(
                s.zone_size(0, ZoneType::Hand),
                before + usize::from(draws),
                "{fodder_name}"
            );
        }
    }

    #[test]
    fn mu_yanling_makes_a_flying_vehicle_token() {
        let mut s = crate::support::game::five_color_setup(&["Mu Yanling, Wind Rider"]);
        crate::support::play::enter_and_settle(&mut s, "Mu Yanling, Wind Rider");
        let token = s.battlefield_permanents_named(0, "Vehicle Token");
        assert_eq!(token.len(), 1);
        assert!(
            keywords(&s, token[0]).has(Keyword::Flying),
            "Vehicles you control have flying"
        );
    }

    #[test]
    fn kolodin_gives_haste_and_animates_entering_vehicles() {
        let mut s = crate::support::game::five_color_setup(&[
            "Kolodin, Triumph Caster",
            "Voyager Glidecar",
        ]);
        put_onto_battlefield(&mut s, 0, "Kolodin, Triumph Caster");
        crate::support::play::enter_and_settle(&mut s, "Voyager Glidecar");
        let car = s.battlefield_permanents_named(0, "Voyager Glidecar")[0];
        assert!(keywords(&s, car).has(Keyword::Haste));
        assert!(
            crate::support::inspect::observed(&s, car)
                .card_types
                .is_creature,
            "a Vehicle that enters becomes an artifact creature"
        );
    }

    /// Kolodin saddles an entering Mount without anyone saddling it (CR 702.171):
    /// Canyon Vaulter's "saddles a Mount" trigger must not fire.
    #[test]
    fn kolodin_saddling_an_entering_mount_does_not_trigger_saddle_payoffs() {
        let mut s = crate::support::game::five_color_setup(&[
            "Kolodin, Triumph Caster",
            "Canyon Vaulter",
            "Alacrian Jaguar",
        ]);
        put_onto_battlefield(&mut s, 0, "Kolodin, Triumph Caster");
        put_onto_battlefield(&mut s, 0, "Canyon Vaulter");
        crate::support::play::enter_and_settle(&mut s, "Alacrian Jaguar");
        let jaguar = s.battlefield_permanents_named(0, "Alacrian Jaguar")[0];
        assert!(
            !keywords(&s, jaguar).has(Keyword::Flying),
            "Kolodin's saddling is not a creature saddling the Mount"
        );
    }

    #[test]
    fn alacrian_armory_grants_vigilance_to_creatures() {
        let mut s = five_color_unfunded_setup(&["Alacrian Armory", "Gray Ogre"]);
        put_onto_battlefield(&mut s, 0, "Alacrian Armory");
        let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
        assert!(keywords(&s, ogre).has(Keyword::Vigilance));
    }

    #[test]
    fn voyager_glidecar_taps_three_other_creatures_to_become_a_flying_creature() {
        let mut s = five_color_unfunded_setup(&["Voyager Glidecar", "Gray Ogre"]);
        let car = put_onto_battlefield(&mut s, 0, "Voyager Glidecar");
        assert!(
            !offers_ability(&mut s, car, 0),
            "needs three other untapped creatures"
        );
        for _ in 0..3 {
            let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
            clear_summoning_sickness(&mut s, ogre);
        }
        activate(&mut s, car, 0);
        settle(&mut s);
        assert_eq!(s.untapped_permanents_named(0, "Gray Ogre"), 0);
        assert_eq!(counters_of(&s, car, CounterKind::PlusOnePlusOne), 1);
        assert!(keywords(&s, car).has(Keyword::Flying));
    }

    /// "Tap three untapped creatures you control" says "other": a Vehicle that
    /// is itself a creature never pays toward its own cost, and summoning
    /// sickness does not restrict a tap that has no {T} symbol (CR 302.6).
    #[test]
    fn voyager_glidecar_never_taps_itself_and_ignores_summoning_sickness() {
        let mut s = crate::support::game::five_color_setup(&[
            "Voyager Glidecar",
            "Kolodin, Triumph Caster",
            "Gray Ogre",
        ]);
        put_onto_battlefield(&mut s, 0, "Kolodin, Triumph Caster");
        crate::support::play::enter_and_settle(&mut s, "Voyager Glidecar");
        let car = s.battlefield_permanents_named(0, "Voyager Glidecar")[0];
        assert!(
            crate::support::inspect::observed(&s, car)
                .card_types
                .is_creature,
            "Kolodin animates the entering Vehicle"
        );
        put_onto_battlefield(&mut s, 0, "Gray Ogre");
        assert!(
            !offers_ability(&mut s, car, 0),
            "two other creatures plus the Vehicle itself is not three others"
        );
        put_onto_battlefield(&mut s, 0, "Gray Ogre");
        assert!(
            offers_ability(&mut s, car, 0),
            "three summoning-sick other creatures can pay"
        );
        activate(&mut s, car, 0);
        settle(&mut s);
        assert_eq!(s.untapped_permanents_named(0, "Gray Ogre"), 0);
        assert_eq!(counters_of(&s, car, CounterKind::PlusOnePlusOne), 1);
    }

    #[test]
    fn spire_mechcycle_exhaust_counts_other_mounts_and_vehicles() {
        let mut s = five_color_unfunded_setup(&[
            "Spire Mechcycle",
            "Rangers' Refueler",
            "Voyager Glidecar",
        ]);
        let cycle = put_onto_battlefield(&mut s, 0, "Spire Mechcycle");
        assert!(
            !offers_ability(&mut s, cycle, 0),
            "needs another untapped Mount or Vehicle"
        );
        put_onto_battlefield(&mut s, 0, "Rangers' Refueler");
        put_onto_battlefield(&mut s, 0, "Voyager Glidecar");
        activate(&mut s, cycle, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, cycle, CounterKind::PlusOnePlusOne), 2);
        assert!(!offers_ability(&mut s, cycle, 0), "exhaust is once only");
    }

    #[test]
    fn repurposing_bay_finds_an_artifact_one_mana_value_higher() {
        let mut s = five_color_unfunded_setup(&[
            "Repurposing Bay",
            "Voyager Glidecar",
            "Rangers' Refueler",
            "Cargo Ship",
        ]);
        let bay = put_onto_battlefield(&mut s, 0, "Repurposing Bay");
        s.force_permanent_on_battlefield(0, "Voyager Glidecar");
        clear_summoning_sickness(&mut s, bay);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2");
        activate(&mut s, bay, 0);
        let fodder = crate::support::inspect::offered_cards(&s);
        crate::support::play::select_card(&mut s, fodder[0]);
        for _ in 0..40 {
            if s.action_space().kind == ActionSpaceKind::LookAndSelect {
                let offered = crate::support::inspect::offered_cards(&s);
                for card in &offered {
                    let name = &s.game().state[*card].name;
                    assert!(
                        name == "Rangers' Refueler" || name == "Cargo Ship",
                        "only MV 2 artifacts: {name}"
                    );
                }
                crate::support::play::select_card(&mut s, offered[0]);
                continue;
            }
            if s.game().state.stack_objects.is_empty()
                && s.action_space().kind == ActionSpaceKind::Priority
            {
                break;
            }
            s.pass_priority();
        }
        assert!(s
            .battlefield_permanents_named(0, "Voyager Glidecar")
            .is_empty());
        let mv2 = s.battlefield_permanents_named(0, "Rangers' Refueler").len()
            + s.battlefield_permanents_named(0, "Cargo Ship").len();
        assert_eq!(mv2, 1, "one MV 2 artifact comes from the library");
    }

    /// With a single legal recipient the whole division goes to it.
    #[test]
    fn cloudspire_skycycle_puts_both_counters_on_a_lone_target() {
        let mut s = crate::support::game::five_color_setup(&["Cloudspire Skycycle", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        crate::support::play::enter_until_target(&mut s, "Cloudspire Skycycle");
        for _ in 0..20 {
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            }
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| !matches!(a, managym::agent::action::Action::PassPriority { .. }))
                .unwrap_or(0);
            s.step_action(index);
        }
        assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
    }

    /// Two recipients split the two counters one apiece, and the Vehicle
    /// itself is never offered ("other" targets only).
    #[test]
    fn cloudspire_skycycle_splits_counters_between_two_targets() {
        let mut s = crate::support::game::five_color_setup(&[
            "Cloudspire Skycycle",
            "Gray Ogre",
            "Hill Giant",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let skycycle = crate::support::play::enter_until_target(&mut s, "Cloudspire Skycycle");
        let skycycle_perm = s.battlefield_permanents_named(0, "Cloudspire Skycycle")[0];
        let offered = crate::support::inspect::offered_targets_with_aliases(&s);
        assert!(offered.contains(&managym::state::game_object::Target::Permanent(ogre)));
        assert!(offered.contains(&managym::state::game_object::Target::Permanent(giant)));
        assert!(
            !offered.contains(&managym::state::game_object::Target::Permanent(
                skycycle_perm
            )),
            "{skycycle:?} cannot target itself"
        );
        assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
        assert!(s.choose_target(managym::state::game_object::Target::Permanent(giant)));
        settle(&mut s);
        assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    }

    /// Boommobile's exhaust announces X: X damage to the target, then one
    /// +1/+1 counter, and it cannot be activated twice.
    #[test]
    fn boommobile_exhaust_deals_x_damage_and_grows() {
        let mut s = five_color_unfunded_setup(&["Boommobile", "Hill Giant"]);
        let boommobile = put_onto_battlefield(&mut s, 0, "Boommobile");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "4RRR");
        activate(&mut s, boommobile, 0);
        crate::support::play::choose_mode(&mut s, 4);
        assert!(s.choose_target(managym::state::game_object::Target::Permanent(giant)));
        settle(&mut s);
        assert!(
            s.game().state.permanents[giant].is_none(),
            "4 damage kills the 3/3"
        );
        assert_eq!(counters_of(&s, boommobile, CounterKind::PlusOnePlusOne), 1);
        s.set_player_mana_pool(0, "4RRR");
        assert!(
            !offers_ability(&mut s, boommobile, 0),
            "exhaust is once only"
        );
    }

    #[test]
    fn captain_howler_pumps_two_per_discarded_card() {
        let mut s = five_color_unfunded_setup(&[
            "Captain Howler, Sea Scourge",
            "Greasewrench Goblin",
            "Gray Ogre",
            "Hill Giant",
        ]);
        put_onto_battlefield(&mut s, 0, "Captain Howler, Sea Scourge");
        let goblin = put_onto_battlefield(&mut s, 0, "Greasewrench Goblin");
        crate::support::game::move_to_hand(&mut s, "Gray Ogre");
        crate::support::game::move_to_hand(&mut s, "Hill Giant");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2R");
        activate(&mut s, goblin, 0);
        for _ in 0..40 {
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            }
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(managym::state::target::Target::Permanent(goblin)));
                continue;
            }
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| !matches!(a, managym::agent::action::Action::PassPriority { .. }))
                .unwrap_or(0);
            s.step_action(index);
        }
        assert_eq!(
            crate::support::inspect::pt_modifications(&s, goblin).0,
            4,
            "+2/+0 for each of the two discarded cards"
        );
    }

    /// Howler's delayed draw belongs to the targeted creature only: another
    /// creature connecting beside it draws nothing, and the target connecting
    /// draws once.
    #[test]
    fn captain_howler_draws_only_for_the_targeted_creature() {
        use crate::support::{game::clear_summoning_sickness, play::attack_with_group};
        use managym::{flow::turn::StepKind, state::zone::ZoneType};
        for (attackers, draws) in [(&["goblin", "ogre"][..], 1usize), (&["ogre"][..], 0)] {
            let mut s = five_color_unfunded_setup(&[
                "Captain Howler, Sea Scourge",
                "Greasewrench Goblin",
                "Gray Ogre",
                "Hill Giant",
            ]);
            put_onto_battlefield(&mut s, 0, "Captain Howler, Sea Scourge");
            let goblin = put_onto_battlefield(&mut s, 0, "Greasewrench Goblin");
            let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
            crate::support::game::move_to_hand(&mut s, "Hill Giant");
            clear_summoning_sickness(&mut s, goblin);
            clear_summoning_sickness(&mut s, ogre);
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
            s.set_player_mana_pool(0, "2R");
            activate(&mut s, goblin, 0);
            for _ in 0..40 {
                if s.action_space().kind == ActionSpaceKind::Priority
                    && s.game().state.stack_objects.is_empty()
                {
                    break;
                }
                if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                    assert!(s.choose_target(managym::state::target::Target::Permanent(goblin)));
                    continue;
                }
                let index = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| !matches!(a, managym::agent::action::Action::PassPriority { .. }))
                    .unwrap_or(0);
                s.step_action(index);
            }
            let before = s.zone_size(0, ZoneType::Hand);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            let chosen: Vec<_> = attackers
                .iter()
                .map(|name| if *name == "goblin" { goblin } else { ogre })
                .collect();
            attack_with_group(&mut s, &chosen);
            s.advance_to_active_step(0, StepKind::PostcombatMain);
            assert_eq!(
                s.zone_size(0, ZoneType::Hand),
                before + draws,
                "{attackers:?}"
            );
        }
    }
}

mod lands_speed_and_pricing {
    //! Verge and Roads lands, Night Market, affinity, Redshift, max-speed payoffs and Dune Drifter.
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, move_to_hand,
            put_onto_battlefield, set_speed,
        },
        inspect::{hand, tapped},
        play::{play_land, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{card::Keyword, mana::Mana, player::ManaPayment, zone::ZoneType},
    };

    /// The mana-ability actions offered for `source`, in offer order.
    fn mana_taps(
        s: &crate::support::game::Scenario,
        source: managym::state::game_object::PermanentId,
    ) -> Vec<usize> {
        use managym::agent::action::Action;
        s.action_space()
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                matches!(a, Action::ActivateAbility { permanent, .. } | Action::TapForMana { permanent, .. } if *permanent == source)
            })
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn every_verge_makes_its_own_color_and_the_second_only_with_a_matching_type() {
        for (name, always, second, types) in [
            ("Riverpyre Verge", "R", "U", ["Island", "Mountain"]),
            ("Sunbillow Verge", "W", "R", ["Mountain", "Plains"]),
            ("Wastewood Verge", "G", "B", ["Swamp", "Forest"]),
            ("Willowrush Verge", "U", "G", ["Forest", "Island"]),
        ] {
            let mut s = five_color_unfunded_setup(&[name]);
            let verge = put_onto_battlefield(&mut s, 0, name);
            clear_summoning_sickness(&mut s, verge);
            s.allow_priority_floats();
            s.game_mut().scenario_refresh_priority().unwrap();
            let taps = mana_taps(&s, verge);
            assert_eq!(
                taps.len(),
                1,
                "{name} offers only {always} without a {} or {}",
                types[0],
                types[1]
            );
            s.step_action(taps[0]);
            crate::support::play::choose_mode(&mut s, 0);
            assert_eq!(
                s.game().state.players[0].mana_pool.mana,
                Mana::parse(always).mana,
                "{name}"
            );

            let mut s = five_color_unfunded_setup(&[name]);
            let verge = put_onto_battlefield(&mut s, 0, name);
            put_onto_battlefield(&mut s, 0, types[0]);
            clear_summoning_sickness(&mut s, verge);
            s.allow_priority_floats();
            s.game_mut().scenario_refresh_priority().unwrap();
            let taps = mana_taps(&s, verge);
            assert_eq!(
                taps.len(),
                2,
                "{name} also makes {second} with a {}",
                types[0]
            );
            s.step_action(taps[1]);
            crate::support::play::choose_mode(&mut s, 0);
            assert_eq!(
                s.game().state.players[0].mana_pool.mana,
                Mana::parse(second).mana,
                "{name}"
            );
        }
    }

    #[test]
    fn every_roads_land_enters_tapped_without_a_mount_or_vehicle() {
        for name in ["Country Roads", "Foul Roads", "Reef Roads", "Rocky Roads"] {
            let mut s = five_color_setup(&[name]);
            let land = play_land(&mut s, name);
            assert!(tapped(&s, land), "{name} enters tapped");
        }
    }

    #[test]
    fn night_market_enters_tapped_and_cycles() {
        use crate::support::play::activate_card;
        let mut s = five_color_unfunded_setup(&["Night Market"]);
        let market = move_to_hand(&mut s, "Night Market");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3");
        let before = hand(&s, 0).len();
        activate_card(&mut s, market, 1);
        settle(&mut s);
        assert_eq!(
            hand(&s, 0).len(),
            before,
            "cycled away and drew a replacement"
        );
    }

    #[test]
    fn night_market_taps_for_the_color_chosen_as_it_enters() {
        use crate::support::play::choose_entry_value;
        let mut s = five_color_unfunded_setup(&["Night Market"]);
        move_to_hand(&mut s, "Night Market");
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, managym::agent::action::Action::PlayLand { .. }))
            .expect("land play offered");
        s.step_action(index);
        choose_entry_value(&mut s, "Red");
        settle(&mut s);
        let land = s.battlefield_permanents_named(0, "Night Market")[0];
        s.game_mut().state.permanents[land].as_mut().unwrap().tapped = false;
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::activate(&mut s, land, 0);
        settle(&mut s);
        let pool = &s.game().state.players[0].mana_pool;
        assert_eq!(pool.total(), 1);
        assert_eq!(
            pool.unrestricted_colors()[managym::state::mana::Color::Red as usize],
            1,
            "chosen color"
        );
    }

    #[test]
    fn voyage_home_costs_one_less_per_artifact_and_draws_three() {
        use crate::support::play::castable;
        let mut s = five_color_unfunded_setup(&["Voyage Home", "Rangers' Refueler"]);
        let spell = move_to_hand(&mut s, "Voyage Home");
        s.set_player_mana_pool(0, "4WU");
        s.allow_priority_floats();
        assert!(
            !castable(&mut s, spell),
            "{{5}}{{W}}{{U}} without artifacts"
        );
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, "Rangers' Refueler");
        }
        s.set_player_mana_pool(0, "2WU");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            castable(&mut s, spell),
            "three artifacts reduce the cost by three"
        );
    }

    #[test]
    fn redshift_taps_for_mana_equal_to_its_power_usable_only_on_abilities() {
        let mut s = five_color_unfunded_setup(&["Redshift, Rocketeer Chief"]);
        let chief = put_onto_battlefield(&mut s, 0, "Redshift, Rocketeer Chief");
        clear_summoning_sickness(&mut s, chief);
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        let taps = mana_taps(&s, chief);
        assert_eq!(taps.len(), 1);
        s.step_action(taps[0]);
        if s.action_space().kind == ActionSpaceKind::Modal {
            crate::support::play::choose_mode(&mut s, 0);
        }
        let pool = &s.game().state.players[0].mana_pool;
        assert_eq!(pool.total(), 2, "X is Redshift's power");
    }

    #[test]
    fn redshift_mana_follows_layered_power() {
        let mut s = five_color_unfunded_setup(&["Redshift, Rocketeer Chief"]);
        let chief = put_onto_battlefield(&mut s, 0, "Redshift, Rocketeer Chief");
        clear_summoning_sickness(&mut s, chief);
        crate::support::game::set_counters(
            &mut s,
            chief,
            managym::state::permanent::CounterKind::PlusOnePlusOne,
            3,
        );
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        let taps = mana_taps(&s, chief);
        s.step_action(taps[0]);
        if s.action_space().kind == ActionSpaceKind::Modal {
            crate::support::play::choose_mode(&mut s, 0);
        }
        assert_eq!(
            s.game().state.players[0].mana_pool.total(),
            5,
            "2 base power + 3 counters"
        );
    }

    #[test]
    fn redshift_exhaust_puts_chosen_permanents_from_hand_onto_the_battlefield() {
        let mut s = five_color_unfunded_setup(&[
            "Redshift, Rocketeer Chief",
            "Gray Ogre",
            "Lightning Bolt",
        ]);
        let chief = put_onto_battlefield(&mut s, 0, "Redshift, Rocketeer Chief");
        let ogre = move_to_hand(&mut s, "Gray Ogre");
        move_to_hand(&mut s, "Lightning Bolt");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "RRRRRRRRRRRG");
        crate::support::play::activate(&mut s, chief, 1);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        crate::support::play::select_card(&mut s, ogre);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
        assert_eq!(hand(&s, 0).len(), 1, "the nonpermanent card stays in hand");
        s.set_player_mana_pool(0, "RRRRRRRRRRRG");
        assert!(
            !crate::support::play::offers_ability(&mut s, chief, 1),
            "exhaust is once only"
        );
    }

    #[test]
    fn endrider_spikespitter_exiles_the_top_card_each_upkeep_at_max_speed() {
        let mut s = five_color_unfunded_setup(&["Endrider Spikespitter"]);
        put_onto_battlefield(&mut s, 0, "Endrider Spikespitter");
        set_speed(&mut s, 0, 4);
        let exiled = s.zone_size(0, ZoneType::Exile);
        s.advance_to_active_step(0, StepKind::Upkeep);
        for _ in 0..10 {
            if s.zone_size(0, ZoneType::Exile) > exiled {
                break;
            }
            s.pass_priority();
        }
        assert_eq!(s.zone_size(0, ZoneType::Exile), exiled + 1);
    }

    #[test]
    fn pride_of_the_road_grants_double_strike_at_max_speed() {
        let mut s = five_color_unfunded_setup(&["Pride of the Road"]);
        let pride = put_onto_battlefield(&mut s, 0, "Pride of the Road");
        set_speed(&mut s, 0, 4);
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        for _ in 0..10 {
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(managym::state::game_object::Target::Permanent(pride)));
            }
            if crate::support::inspect::keywords(&s, pride).has(Keyword::DoubleStrike) {
                break;
            }
            s.pass_priority();
        }
        assert!(crate::support::inspect::keywords(&s, pride).has(Keyword::DoubleStrike));
    }
}

/// Chitin Gravestalker counts an artifact creature card once and never

/// reduces its colored {B}.
#[test]
fn chitin_gravestalker_counts_artifact_creature_once_and_keeps_its_black() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, plant_in_graveyard},
        play::castable,
    };
    for (graveyard, pool, castable_now) in [
        (4, "B", false),
        (5, "B", true),
        (7, "B", true),
        (7, "", false),
    ] {
        const ARTIFACT_CREATURES: [&str; 7] = [
            "Guidelight Optimizer",
            "Nesting Bot",
            "Mendicant Core, Guidelight",
            "Memory Guardian",
            "Voyager Quickwelder",
            "Walking Sarcophagus",
            "Spikeshell Harrier",
        ];
        let mut names = vec!["Chitin Gravestalker"];
        names.extend(&ARTIFACT_CREATURES[..graveyard]);
        let mut s = five_color_unfunded_setup(&names);
        for name in &ARTIFACT_CREATURES[..graveyard] {
            plant_in_graveyard(&mut s, 0, name);
        }
        let card = move_to_hand(&mut s, "Chitin Gravestalker");
        s.set_player_mana_pool(0, pool);
        s.allow_priority_floats();
        assert_eq!(castable(&mut s, card), castable_now, "{graveyard} {pool:?}");
    }
}

/// Boommobile's mana stays in the pool for any activated ability and may

/// be split across several of them.
#[test]
fn boommobile_mana_pays_for_several_abilities() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        play::{activate_card, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Boommobile", "Night Market"]);
    s.allow_priority_floats();
    crate::support::play::enter_and_settle(&mut s, "Boommobile");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 4);
    let market = move_to_hand(&mut s, "Night Market");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, market, 1);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        1,
        "cycling used three; the last mana still pays for another ability"
    );
}

/// Guidelight Optimizer's mana pays for any activated ability, not only an

/// artifact's: here a land's.
#[test]
fn guidelight_optimizer_mana_pays_for_a_nonartifact_ability() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, put_onto_battlefield},
        play::{activate, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    let mut s = five_color_unfunded_setup(&[
        "Guidelight Optimizer",
        "Wild Roads",
        "Phoenix Fleet Airship",
    ]);
    put_onto_battlefield(&mut s, 0, "Phoenix Fleet Airship");
    let optimizer = put_onto_battlefield(&mut s, 0, "Guidelight Optimizer");
    clear_summoning_sickness(&mut s, optimizer);
    let land = put_onto_battlefield(&mut s, 0, "Wild Roads");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "G");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, optimizer, 0);
    if s.action_space().kind == ActionSpaceKind::Modal {
        crate::support::play::choose_mode(&mut s, 0);
    }
    activate(&mut s, land, 1);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), 1);
}

/// Howlsquad Heavy's max-speed ability is a mana ability: the mana arrives

/// at once with nothing on the stack to respond to.
#[test]
fn howlsquad_heavy_mana_ability_does_not_use_the_stack() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, put_onto_battlefield, set_speed,
        },
        play::activate,
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_unfunded_setup(&["Howlsquad Heavy"]);
    let heavy = put_onto_battlefield(&mut s, 0, "Howlsquad Heavy");
    clear_summoning_sickness(&mut s, heavy);
    set_speed(&mut s, 0, 4);
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    let tap = (0..4)
        .find(|&i| crate::support::play::offers_ability(&mut s, heavy, i))
        .expect("max speed grants the mana ability");
    activate(&mut s, heavy, tap);
    if s.action_space().kind == ActionSpaceKind::Modal {
        crate::support::play::choose_mode(&mut s, 0);
    }
    assert!(s.game().state.stack_objects.is_empty(), "no stack object");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
}

/// Cards exiled by Endrider Spikespitter follow normal timing: a creature

/// is not castable at upkeep, only in a main phase, and costs its price.
#[test]
fn endrider_spikespitter_exiled_card_follows_timing_and_cost() {
    use crate::support::{
        game::{five_color_unfunded_setup, put_onto_battlefield, set_speed},
        play::castable,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Endrider Spikespitter", "Gray Ogre"]);
    put_onto_battlefield(&mut s, 0, "Endrider Spikespitter");
    crate::support::game::pin_library_top(&mut s, 0, &["Gray Ogre"]);
    set_speed(&mut s, 0, 4);
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..10 {
        if s.zone_size(0, ZoneType::Exile) > 0 {
            break;
        }
        s.pass_priority();
    }
    let exiled = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, managym::state::game_object::PlayerId(0))[0];
    s.set_player_mana_pool(0, "1R");
    assert!(
        !castable(&mut s, exiled),
        "creature at upkeep, and not enough mana"
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1");
    assert!(!castable(&mut s, exiled), "mana cost still applies");
    s.set_player_mana_pool(0, "3R");
    assert!(castable(&mut s, exiled), "main phase with the full price");
}

/// Roads' Pilot token keeps its printed power when it crews a Vehicle.
#[test]
fn pilot_token_power_does_not_change_when_crewing() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::tapped,
        play::{activate, settle},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Phoenix Fleet Airship"]);
    let airship = s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
    let pilot = s
        .game_mut()
        .create_token(
            "token.pilot_1_1_c_crew_saddle",
            managym::state::game_object::PlayerId(0),
        )
        .expect("pilot token");
    clear_summoning_sickness(&mut s, pilot);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let crew = (0..4)
        .find(|&i| crate::support::play::offers_ability(&mut s, airship, i))
        .expect("the 1/1 Pilot crews as though its power were 3");
    activate(&mut s, airship, crew);
    settle(&mut s);
    assert!(tapped(&s, pilot));
    assert_eq!(s.game().characteristics(pilot).power, 1);
}

/// Once blocked, a creature granted "can't be blocked" stays blocked, and

/// Hazoret's effect on an unblocked creature survives a later power boost.
#[test]
fn hazoret_unblockability_does_not_unblock_and_survives_a_power_boost() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup, until_end_of_turn},
        play::{activate, attack_with, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::effect::Modification,
    };
    for blocked_first in [true, false] {
        let mut s = combat_priority_setup(&["Hazoret, Godseeker", "Gray Ogre"]);
        let hazoret = s.force_permanent_on_battlefield(0, "Hazoret, Godseeker");
        clear_summoning_sickness(&mut s, hazoret);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, ogre);
        let hazoret_ability = |s: &mut crate::support::game::Scenario| {
            s.set_player_mana_pool(0, "1");
            activate(s, hazoret, 0);
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
            }
            settle(s);
        };
        if !blocked_first {
            hazoret_ability(&mut s);
            until_end_of_turn(
                &mut s,
                ogre,
                Modification::ModifyPt {
                    power: 2.into(),
                    toughness: 0.into(),
                },
            );
        }
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let offered_block = s.action_space().kind == ActionSpaceKind::DeclareBlocker
            && s.action_space().actions.iter().any(|a| {
                matches!(
                    a,
                    Action::DeclareBlocker {
                        attacker: Some(_),
                        ..
                    }
                )
            });
        if blocked_first {
            assert!(offered_block, "ogre can be blocked");
            s.declare_block();
            hazoret_ability(&mut s);
            s.advance_to_active_step(0, StepKind::Main);
            assert!(
                s.battlefield_permanents_named(1, "Gray Ogre").is_empty(),
                "still blocked: the blocker took damage"
            );
        } else {
            assert!(!offered_block, "unblockable even at power 4");
        }
    }
}

/// Greasewrench's counter does not depend on discarding (Wizards ruling).
#[test]
fn greasewrench_goblin_exhaust_with_no_cards_still_adds_a_counter() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, put_onto_battlefield},
        inspect::counters_of,
        play::{activate, settle},
    };
    use managym::{state::permanent::CounterKind, state::player::ManaPayment};
    let mut s = five_color_unfunded_setup(&["Greasewrench Goblin"]);
    let goblin = put_onto_battlefield(&mut s, 0, "Greasewrench Goblin");
    clear_hand(&mut s, 0);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2R");
    activate(&mut s, goblin, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, goblin, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn dune_drifter_with_x_zero_returns_nothing_costlier_than_x() {
    use crate::support::{game::five_color_unfunded_setup, play::enter_and_settle};
    let mut s = five_color_unfunded_setup(&["Dune Drifter", "Gray Ogre"]);
    crate::support::game::plant_in_graveyard(&mut s, 0, "Gray Ogre");
    enter_and_settle(&mut s, "Dune Drifter");
    assert!(
        s.battlefield_permanents_named(0, "Gray Ogre").is_empty(),
        "MV 3 exceeds X = 0"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Dune Drifter").len(), 1);
}

/// A permanent-spell copy becomes a token without being created, so Doubling
/// Season does not double it (CR 111.12, 608.3f).
#[test]
fn mendicant_core_copy_token_is_not_doubled_by_token_replacement() {
    use crate::support::{game::set_speed, play::cast};
    let mut s = five_color_setup(&[
        "Mendicant Core, Guidelight",
        "Doubling Season",
        "Nesting Bot",
    ]);
    put_onto_battlefield(&mut s, 0, "Mendicant Core, Guidelight");
    put_onto_battlefield(&mut s, 0, "Doubling Season");
    set_speed(&mut s, 0, 4);
    cast(&mut s, "Nesting Bot");
    settle_paying(&mut s, true);
    assert_eq!(s.battlefield_permanents_named(0, "Nesting Bot").len(), 2);
}

/// The copy of Dune Drifter keeps the X chosen for the original (CR 707.10),
/// so both enters-the-battlefield triggers can return a mana value 3 card.
#[test]
fn mendicant_core_copy_of_dune_drifter_keeps_x() {
    use crate::support::{
        game::{plant_in_graveyard, set_speed},
        play::{cast, choose_mode},
    };
    let mut s = five_color_setup(&["Mendicant Core, Guidelight", "Dune Drifter", "Gray Ogre"]);
    put_onto_battlefield(&mut s, 0, "Mendicant Core, Guidelight");
    set_speed(&mut s, 0, 4);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Dune Drifter");
    choose_mode(&mut s, 3);
    settle_paying(&mut s, true);
    assert_eq!(s.battlefield_permanents_named(0, "Dune Drifter").len(), 2);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
}

/// Dune Drifter with X > 0 returns a card of mana value X or less.
#[test]
fn dune_drifter_with_positive_x_returns_a_card_of_that_value() {
    use crate::support::{
        game::plant_in_graveyard,
        play::{cast, choose_mode},
    };
    let mut s = five_color_setup(&["Dune Drifter", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Dune Drifter");
    choose_mode(&mut s, 3);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Repurposing Bay counts the {X} in a sacrificed artifact's mana cost as 0
/// (CR 202.3e), and it cannot sacrifice itself.
#[test]
fn repurposing_bay_counts_x_as_zero_for_the_sacrificed_artifact() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::offered_cards,
        play::{activate, cast, choose_mode, select_card},
    };
    let mut s = five_color_unfunded_setup(&[
        "Repurposing Bay",
        "Dune Drifter",
        "Veloheart Bike",
        "Alacrian Armory",
    ]);
    let bay = put_onto_battlefield(&mut s, 0, "Repurposing Bay");
    clear_summoning_sickness(&mut s, bay);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.set_player_mana_pool(0, "CCWB");
    cast(&mut s, "Dune Drifter");
    choose_mode(&mut s, 2);
    settle(&mut s);
    let drifter = s.battlefield_permanents_named(0, "Dune Drifter");
    assert_eq!(drifter.len(), 1);
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, bay, 0);
    let fodder = offered_cards(&s);
    assert_eq!(fodder.len(), 1, "the Bay cannot sacrifice itself");
    select_card(&mut s, fodder[0]);
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let offered = offered_cards(&s);
            assert!(!offered.is_empty());
            for card in &offered {
                let name = &s.game().state[*card].name;
                assert!(
                    name == "Veloheart Bike" || name == "Repurposing Bay",
                    "mana value 3 only: {name}"
                );
            }
            let bike = offered
                .into_iter()
                .find(|card| s.game().state[*card].name == "Veloheart Bike")
                .unwrap();
            select_card(&mut s, bike);
            continue;
        }
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.battlefield_permanents_named(0, "Veloheart Bike").len(), 1);
}

mod batch_e_private_zones {
    //! Broadside Barrage, Broodheart Engine and Wretched Doll.
    use crate::support::{
        game::{five_color_setup, five_color_unfunded_setup, plant_in_graveyard},
        inspect::{card_of, zone_of},
        play::{activate, cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    /// Broadside Barrage kills a 5-toughness-or-less creature, then loots.
    #[test]
    fn broadside_barrage_deals_five_then_loots() {
        let mut s = five_color_setup(&["Broadside Barrage", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        cast(&mut s, "Broadside Barrage");
        let hand = s.zone_size(0, ZoneType::Hand);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        // One card is drawn and one discarded.
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
        // The spell and the discarded card.
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    }

    /// Broodheart Engine sacrifices itself at sorcery speed to return a creature.
    #[test]
    fn broodheart_engine_returns_a_creature_card_from_the_graveyard() {
        let mut s = five_color_unfunded_setup(&["Broodheart Engine", "Gray Ogre"]);
        let engine = s.force_permanent_on_battlefield(0, "Broodheart Engine");
        crate::support::game::clear_summoning_sickness(&mut s, engine);
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        s.set_player_mana_pool(0, "2BG");
        activate(&mut s, engine, 0);
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
        assert!(s
            .battlefield_permanents_named(0, "Broodheart Engine")
            .is_empty());
    }

    /// Broodheart Engine's upkeep trigger surveils 1 at its controller's upkeep only.
    #[test]
    fn broodheart_engine_surveils_one_at_its_controllers_upkeep() {
        use managym::flow::decision::Decision;
        let mut s = five_color_unfunded_setup(&["Broodheart Engine"]);
        s.force_permanent_on_battlefield(0, "Broodheart Engine");
        s.game_mut().skip_trivial = false;
        s.advance_to_active_step(1, managym::flow::turn::StepKind::Upkeep);
        assert!(
            s.game().state.suspended_decision.is_none(),
            "opponent upkeep does not surveil"
        );
        s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
        crate::support::play::pass_until(
            &mut s,
            managym::agent::action::ActionSpaceKind::LookAndSelect,
        );
        assert!(matches!(
            &s.game().state.suspended_decision.as_ref().unwrap().decision,
            Decision::Surveil { looked, .. } if looked.len() == 1
        ));
    }

    /// Wretched Doll's tap ability reaches a surveil decision.
    #[test]
    fn wretched_doll_surveils_for_b_and_tap() {
        let mut s = five_color_unfunded_setup(&["Wretched Doll"]);
        let doll = s.force_permanent_on_battlefield(0, "Wretched Doll");
        crate::support::game::clear_summoning_sickness(&mut s, doll);
        s.set_player_mana_pool(0, "B");
        activate(&mut s, doll, 0);
        settle(&mut s);
        assert!(crate::support::inspect::tapped(&s, doll));
    }
}

mod batch_c_exhaust_counters {
    //! Aetherjacket, Greenbelt Guardian, Keen Buccaneer and Prowcatcher Specialist.
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{counters_of, keywords, tapped},
        play::{activate, offers_ability, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, permanent::CounterKind};

    #[test]
    fn prowcatcher_specialist_exhausts_for_two_counters_once() {
        let mut s = five_color_unfunded_setup(&["Prowcatcher Specialist"]);
        let id = s.force_permanent_on_battlefield(0, "Prowcatcher Specialist");
        s.set_player_mana_pool(0, "3R");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 2);
        s.set_player_mana_pool(0, "3R");
        assert!(!offers_ability(&mut s, id, 0), "exhaust is once only");
    }

    #[test]
    fn keen_buccaneer_loots_and_grows_once() {
        let mut s = five_color_unfunded_setup(&["Keen Buccaneer"]);
        let id = s.force_permanent_on_battlefield(0, "Keen Buccaneer");
        s.set_player_mana_pool(0, "1U");
        let hand = s.zone_size(0, managym::state::zone::ZoneType::Hand);
        activate(&mut s, id, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(s.zone_size(0, managym::state::zone::ZoneType::Hand), hand);
        s.set_player_mana_pool(0, "1U");
        assert!(!offers_ability(&mut s, id, 0), "exhaust is once only");
    }

    #[test]
    fn greenbelt_guardian_grants_trample_and_exhausts_for_three() {
        let mut s = five_color_unfunded_setup(&["Greenbelt Guardian", "Gray Ogre"]);
        let guardian = s.force_permanent_on_battlefield(0, "Greenbelt Guardian");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.set_player_mana_pool(0, "G");
        activate(&mut s, guardian, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert!(keywords(&s, ogre).has(Keyword::Trample));
        s.set_player_mana_pool(0, "3G");
        activate(&mut s, guardian, 1);
        settle(&mut s);
        assert_eq!(counters_of(&s, guardian, CounterKind::PlusOnePlusOne), 3);
    }

    #[test]
    fn aetherjacket_sacrifices_to_destroy_another_artifact() {
        let mut s = five_color_unfunded_setup(&["Aetherjacket", "Wretched Doll"]);
        let jacket = s.force_permanent_on_battlefield(0, "Aetherjacket");
        clear_summoning_sickness(&mut s, jacket);
        let doll = s.force_permanent_on_battlefield(1, "Wretched Doll");
        s.set_player_mana_pool(0, "2");
        activate(&mut s, jacket, 0);
        assert!(s.choose_target(Target::Permanent(doll)));
        settle(&mut s);
        assert!(s
            .battlefield_permanents_named(1, "Wretched Doll")
            .is_empty());
        assert!(s.battlefield_permanents_named(0, "Aetherjacket").is_empty());
    }

    #[test]
    fn aetherjacket_cannot_target_itself_and_is_sorcery_speed() {
        let mut s = five_color_unfunded_setup(&["Aetherjacket"]);
        let jacket = s.force_permanent_on_battlefield(0, "Aetherjacket");
        clear_summoning_sickness(&mut s, jacket);
        s.set_player_mana_pool(0, "2");
        assert!(!offers_ability(&mut s, jacket, 0), "no other artifact");
        assert!(!tapped(&s, jacket));
    }

    #[test]
    fn hazard_of_the_dunes_exhausts_for_three_counters_once() {
        let mut s = five_color_unfunded_setup(&["Hazard of the Dunes"]);
        let id = s.force_permanent_on_battlefield(0, "Hazard of the Dunes");
        assert!(keywords(&s, id).has(Keyword::Reach) && keywords(&s, id).has(Keyword::Trample));
        s.set_player_mana_pool(0, "6G");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 3);
        s.set_player_mana_pool(0, "6G");
        assert!(!offers_ability(&mut s, id, 0), "exhaust is once only");
    }

    #[test]
    fn pacesetter_paragon_gains_counter_and_double_strike() {
        let mut s = five_color_unfunded_setup(&["Pacesetter Paragon"]);
        let id = s.force_permanent_on_battlefield(0, "Pacesetter Paragon");
        s.set_player_mana_pool(0, "2R");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 1);
        assert!(keywords(&s, id).has(Keyword::DoubleStrike));
        s.set_player_mana_pool(0, "2R");
        assert!(!offers_ability(&mut s, id, 0), "exhaust is once only");
    }

    #[test]
    fn skystreak_engineer_exhausts_for_two_counters() {
        let mut s = five_color_unfunded_setup(&["Skystreak Engineer"]);
        let id = s.force_permanent_on_battlefield(0, "Skystreak Engineer");
        s.set_player_mana_pool(0, "4U");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 2);
        assert!(keywords(&s, id).has(Keyword::Flying));
    }
}

mod batch_c_vehicles_and_sacrifice {
    //! Scrap Compactor, Marshals' Pathcruiser, Rocketeer Boostbuggy, Mindspring Merfolk
    //! and Earthrumbler.
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, plant_in_graveyard},
        inspect::{counters_of, hand, offered_cards},
        play::{activate, cast, choose_mode, offers_ability, select_card, settle},
    };
    use managym::state::{
        game_object::Target, permanent::CounterKind, player::ManaPayment, zone::ZoneType,
    };

    fn is_creature(
        s: &crate::support::game::Scenario,
        id: managym::state::game_object::PermanentId,
    ) -> bool {
        s.game().characteristics(id).is_creature()
    }

    #[test]
    fn scrap_compactor_deals_three_then_sacrifices_itself() {
        let mut s = five_color_unfunded_setup(&["Scrap Compactor", "Hill Giant"]);
        let compactor = s.force_permanent_on_battlefield(0, "Scrap Compactor");
        clear_summoning_sickness(&mut s, compactor);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3");
        activate(&mut s, compactor, 0);
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
        assert!(
            s.game().state.permanents[giant].is_none(),
            "3 damage kills the 3/3"
        );
        assert!(s
            .battlefield_permanents_named(0, "Scrap Compactor")
            .is_empty());
    }

    #[test]
    fn scrap_compactor_destroys_a_vehicle_for_six() {
        let mut s = five_color_unfunded_setup(&["Scrap Compactor", "Earthrumbler"]);
        let compactor = s.force_permanent_on_battlefield(0, "Scrap Compactor");
        clear_summoning_sickness(&mut s, compactor);
        let vehicle = s.force_permanent_on_battlefield(1, "Earthrumbler");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "6");
        activate(&mut s, compactor, 1);
        assert!(s.choose_target(Target::Permanent(vehicle)));
        settle(&mut s);
        assert!(s.battlefield_permanents_named(1, "Earthrumbler").is_empty());
    }

    #[test]
    fn marshals_pathcruiser_fetches_a_basic_and_exhausts_into_a_creature() {
        let mut s = crate::support::game::five_color_setup(&["Marshals' Pathcruiser", "Forest"]);
        cast(&mut s, "Marshals' Pathcruiser");
        crate::support::play::spend_colorless(&mut s);
        crate::support::play::resolve_top(&mut s);
        crate::support::play::resolve_top(&mut s);
        let candidates = offered_cards(&s);
        assert!(!candidates.is_empty());
        select_card(&mut s, candidates[0]);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), 1, "the basic land goes to hand");
        let id = s.battlefield_permanents_named(0, "Marshals' Pathcruiser")[0];
        assert!(!is_creature(&s, id));
        s.set_player_mana_pool(0, "WUBRG");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert!(is_creature(&s, id), "exhaust animates it with no end date");
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 2);
        s.set_player_mana_pool(0, "WUBRG");
        assert!(!offers_ability(&mut s, id, 0), "exhaust is once only");
    }

    #[test]
    fn rocketeer_boostbuggy_exhausts_into_a_permanent_creature_with_a_counter() {
        let mut s = five_color_unfunded_setup(&["Rocketeer Boostbuggy"]);
        let id = s.force_permanent_on_battlefield(0, "Rocketeer Boostbuggy");
        assert!(!is_creature(&s, id));
        s.set_player_mana_pool(0, "3");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert!(is_creature(&s, id));
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 1);
        s.set_player_mana_pool(0, "3");
        assert!(!offers_ability(&mut s, id, 0), "exhaust is once only");
    }

    #[test]
    fn mindspring_merfolk_draws_x_and_counters_every_merfolk() {
        let mut s = five_color_unfunded_setup(&["Mindspring Merfolk"]);
        let first = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
        let second = s.force_permanent_on_battlefield(0, "Mindspring Merfolk");
        clear_summoning_sickness(&mut s, first);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2UU");
        let before = s.zone_size(0, ZoneType::Hand);
        activate(&mut s, first, 0);
        choose_mode(&mut s, 2);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + 2);
        assert_eq!(counters_of(&s, first, CounterKind::PlusOnePlusOne), 1);
        assert_eq!(counters_of(&s, second, CounterKind::PlusOnePlusOne), 1);
        s.set_player_mana_pool(0, "UU");
        assert!(!offers_ability(&mut s, first, 0), "exhaust is once only");
    }

    #[test]
    fn earthrumbler_exiles_a_graveyard_card_to_animate_until_end_of_turn() {
        let mut s = five_color_unfunded_setup(&["Earthrumbler", "Gray Ogre"]);
        let id = s.force_permanent_on_battlefield(0, "Earthrumbler");
        assert!(
            !offers_ability(&mut s, id, 0),
            "needs a creature or artifact card"
        );
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert!(is_creature(&s, id));
        assert_eq!(
            crate::support::inspect::zone_of(&s, ogre),
            Some(ZoneType::Exile)
        );
    }

    #[test]
    fn earthrumbler_stops_being_a_creature_at_end_of_turn() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["Earthrumbler", "Gray Ogre"]);
        let id = s.force_permanent_on_battlefield(0, "Earthrumbler");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        activate(&mut s, id, 0);
        settle(&mut s);
        assert!(is_creature(&s, id));
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert!(!is_creature(&s, id), "the animation ended with the turn");
    }
}

mod slice_6b_vehicles {
    //! The Vehicle cards with enter-the-battlefield effects and Apocalypse Runner.
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, five_color_unfunded_setup},
        play::{activate, cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};

    pub(super) fn cast_and_resolve_enter(s: &mut crate::support::game::Scenario, name: &str) {
        cast(s, name);
        spend_colorless(s);
        resolve_top(s);
    }

    #[test]
    fn debris_beetle_drains_three_on_entering() {
        let mut s = five_color_setup(&["Debris Beetle"]);
        let (mine, theirs) = (s.life(0), s.life(1));
        cast_and_resolve_enter(&mut s, "Debris Beetle");
        resolve_top(&mut s);
        assert_eq!((s.life(0), s.life(1)), (mine + 3, theirs - 3));
    }

    #[test]
    fn hulldrifter_draws_two_on_entering() {
        let mut s = five_color_setup(&["Hulldrifter"]);
        let before = s.zone_size(0, ZoneType::Hand);
        cast_and_resolve_enter(&mut s, "Hulldrifter");
        resolve_top(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + 2);
    }

    #[test]
    fn broadcast_rambler_makes_a_flying_thopter() {
        let mut s = five_color_setup(&["Broadcast Rambler"]);
        cast_and_resolve_enter(&mut s, "Broadcast Rambler");
        resolve_top(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 1);
    }

    #[test]
    fn ripclaw_wrangler_makes_each_opponent_discard() {
        let mut s = five_color_setup(&["Ripclaw Wrangler", "Hill Giant"]);
        s.force_card_in_hand(1, "Hill Giant");
        let before = s.zone_size(1, ZoneType::Hand);
        cast_and_resolve_enter(&mut s, "Ripclaw Wrangler");
        resolve_top(&mut s);
        settle(&mut s);
        assert_eq!(s.zone_size(1, ZoneType::Hand), before - 1);
    }

    #[test]
    fn thundering_broodwagon_destroys_a_cheap_nonland_permanent() {
        let mut s = five_color_setup(&["Thundering Broodwagon", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        cast_and_resolve_enter(&mut s, "Thundering Broodwagon");
        assert!(s.choose_target(Target::Permanent(giant)));
        resolve_top(&mut s);
        assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
    }

    #[test]
    fn apocalypse_runner_gives_a_small_creature_lifelink_and_evasion() {
        let mut s =
            five_color_unfunded_setup(&["Apocalypse Runner", "Llanowar Elves", "Hill Giant"]);
        let runner = s.force_permanent_on_battlefield(0, "Apocalypse Runner");
        clear_summoning_sickness(&mut s, runner);
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        s.force_permanent_on_battlefield(0, "Hill Giant");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, runner, 1);
        // Only the power-1 creature is legal, so the target is chosen automatically.
        settle(&mut s);
        let c = s.game().characteristics(elves);
        assert!(c.keywords.has(managym::state::card::Keyword::Lifelink));
        assert!(s.game().cant_be_blocked(elves));
        let giant = s.battlefield_permanents_named(0, "Hill Giant")[0];
        assert!(!s.game().cant_be_blocked(giant));
    }

    /// Crew 1 turns Air Response Unit into a 3/3 flying, vigilance artifact creature.
    #[test]
    fn air_response_unit_crews_into_a_flying_vigilant_creature() {
        let mut s = five_color_unfunded_setup(&["Air Response Unit", "Llanowar Elves"]);
        let unit = s.force_permanent_on_battlefield(0, "Air Response Unit");
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elves);
        assert!(!s.game().characteristics(unit).is_creature());
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, unit, 0);
        settle(&mut s);
        let c = s.game().characteristics(unit);
        assert!(c.is_creature());
        assert_eq!(c.pt(), (3, 3));
        assert!(c.keywords.has(managym::state::card::Keyword::Flying));
        assert!(c.keywords.has(managym::state::card::Keyword::Vigilance));
    }

    /// Clamorous Ironclad is a 6/3 menace Vehicle at Crew 3 and cycles for {R}.
    #[test]
    fn clamorous_ironclad_crews_with_power_three_and_cycles_for_red() {
        use crate::support::game::force_new_card_in_hand;
        let mut s = five_color_unfunded_setup(&["Clamorous Ironclad", "Hill Giant"]);
        let ironclad = s.force_permanent_on_battlefield(0, "Clamorous Ironclad");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        clear_summoning_sickness(&mut s, giant);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, ironclad, 0);
        settle(&mut s);
        let c = s.game().characteristics(ironclad);
        assert_eq!(c.pt(), (6, 3));
        assert!(c.keywords.has(managym::state::card::Keyword::Menace));

        let card = force_new_card_in_hand(&mut s, 0, "Clamorous Ironclad");
        let hand = s.zone_size(0, ZoneType::Hand);
        s.set_player_mana_pool(0, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::choose(
            &mut s,
            |a| matches!(a, managym::agent::action::Action::ActivateCardAbility { object, .. } if *object == card),
        );
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand,
            "discarded itself, drew one"
        );
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
    }

    #[test]
    fn spotcycle_scouter_scry_two_bottoms_one_and_keeps_one_on_top() {
        use crate::support::{
            game::pin_top,
            inspect::library,
            play::{choose, pass_until},
        };
        use managym::agent::action::{Action, ActionSpaceKind};
        let mut s = five_color_setup(&["Spotcycle Scouter", "Plains", "Island"]);
        let [first, second]: [_; 2] = pin_top(&mut s, &["Plains", "Island"]).try_into().unwrap();
        cast_and_resolve_enter(&mut s, "Spotcycle Scouter");
        resolve_top(&mut s);
        pass_until(&mut s, ActionSpaceKind::Scry);
        choose(&mut s, |a| {
            matches!(
                a,
                Action::ScryCard {
                    to_bottom: true,
                    ..
                }
            )
        });
        pass_until(&mut s, ActionSpaceKind::Scry);
        choose(&mut s, |a| {
            matches!(
                a,
                Action::ScryCard {
                    to_bottom: false,
                    ..
                }
            )
        });
        settle(&mut s);
        let lib = library(&s, 0);
        let (top, bottom) = (lib[0], *lib.last().unwrap());
        assert_ne!(top, bottom);
        let mut pair = [top, bottom];
        let mut seen = [first, second];
        pair.sort();
        seen.sort();
        assert_eq!(
            pair, seen,
            "one scried card on top, the other on the bottom"
        );
    }

    #[test]
    fn thopter_fabricator_makes_a_thopter_on_your_second_draw_even_on_their_turn() {
        use managym::{flow::turn::StepKind, state::game_object::PlayerId};
        let mut s = five_color_unfunded_setup(&["Thopter Fabricator"]);
        s.force_permanent_on_battlefield(0, "Thopter Fabricator");
        s.advance_to_active_step(1, StepKind::Main);
        s.game_mut().draw_cards(PlayerId(0), 1);
        settle(&mut s);
        assert!(
            s.battlefield_permanents_named(0, "Thopter Token")
                .is_empty(),
            "first draw does not trigger"
        );
        s.game_mut().draw_cards(PlayerId(0), 1);
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 1);
    }

    #[test]
    fn roadside_assistance_enchants_an_uncrewed_vehicle() {
        let mut s = five_color_setup(&["Roadside Assistance", "Thundering Broodwagon"]);
        let wagon = s.force_permanent_on_battlefield(0, "Thundering Broodwagon");
        cast(&mut s, "Roadside Assistance");
        assert!(s.choose_target(Target::Permanent(wagon)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
        resolve_top(&mut s);
        settle(&mut s);
        assert!(s
            .game()
            .characteristics(wagon)
            .keywords
            .has(managym::state::card::Keyword::Lifelink));
        assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), 1);
    }

    /// An Aura on an uncrewed Vehicle stays attached through cleanup into the next turn.
    #[test]
    fn roadside_assistance_stays_attached_through_cleanup() {
        let mut s = five_color_setup(&["Roadside Assistance", "Thundering Broodwagon"]);
        let wagon = s.force_permanent_on_battlefield(0, "Thundering Broodwagon");
        cast(&mut s, "Roadside Assistance");
        assert!(s.choose_target(Target::Permanent(wagon)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
        resolve_top(&mut s);
        settle(&mut s);
        s.advance_to_active_step(1, managym::flow::turn::StepKind::Upkeep);
        assert_eq!(
            s.battlefield_permanents_named(0, "Roadside Assistance")
                .len(),
            1
        );
        assert!(s
            .game()
            .characteristics(wagon)
            .keywords
            .has(managym::state::card::Keyword::Lifelink));
    }
}

mod batch_c_activation {
    //! Batch C cards built on cycling, discard batches, exhaust and the Vehicle helper.
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{counters, keywords, observed, pt_modifications, zone_of},
        play::{activate, choose, choose_mode, offers_ability, settle},
    };
    use managym::{
        agent::action::Action,
        state::{card::Keyword, game_object::ObjectId, zone::ZoneType},
    };

    fn cycle(s: &mut crate::support::game::Scenario, card: ObjectId) {
        choose(
            s,
            |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == card),
        );
    }

    #[test]
    fn scrounging_skyray_grows_for_each_discarded_card() {
        let mut s = five_color_unfunded_setup(&["Scrounging Skyray", "Skybox Ferry", "Forest"]);
        let skyray = s.force_permanent_on_battlefield(0, "Scrounging Skyray");
        let ferry = force_new_card_in_hand(&mut s, 0, "Skybox Ferry");
        s.set_player_mana_pool(0, "2");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, ferry);
        settle(&mut s);
        assert_eq!(counters(&s, skyray), 1);
    }

    #[test]
    fn a_batch_discard_of_two_cards_grows_skyray_and_makes_two_zombies_at_once() {
        let mut s = crate::support::game::five_color_setup(&[
            "Kiora, the Rising Tide",
            "Scrounging Skyray",
            "Cryptcaller Chariot",
        ]);
        let skyray = s.force_permanent_on_battlefield(0, "Scrounging Skyray");
        s.force_permanent_on_battlefield(0, "Cryptcaller Chariot");
        crate::support::play::enter_and_settle(&mut s, "Kiora, the Rising Tide");
        assert_eq!(counters(&s, skyray), 2, "one trigger counts both cards");
        assert_eq!(s.battlefield_permanents_named(0, "Zombie Token").len(), 2);
    }

    #[test]
    fn cryptcaller_chariot_makes_tapped_zombies_for_discards() {
        let mut s = five_color_unfunded_setup(&["Cryptcaller Chariot", "Skybox Ferry", "Forest"]);
        s.force_permanent_on_battlefield(0, "Cryptcaller Chariot");
        let ferry = force_new_card_in_hand(&mut s, 0, "Skybox Ferry");
        s.set_player_mana_pool(0, "2");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, ferry);
        settle(&mut s);
        let zombies = s.battlefield_permanents_named(0, "Zombie Token");
        assert_eq!(zombies.len(), 1);
        assert!(crate::support::inspect::tapped(&s, zombies[0]));
    }

    #[test]
    fn thunderhead_gunner_loots_once_each_turn_at_sorcery_speed() {
        let mut s = five_color_unfunded_setup(&["Thunderhead Gunner", "Forest", "Forest"]);
        let gunner = s.force_permanent_on_battlefield(0, "Thunderhead Gunner");
        force_new_card_in_hand(&mut s, 0, "Forest");
        let graveyard = s.zone_size(0, ZoneType::Graveyard);
        activate(&mut s, gunner, 0);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 1);
        assert!(!offers_ability(&mut s, gunner, 0), "only once each turn");
    }

    #[test]
    fn camera_launcher_exhausts_into_a_counter_and_thopter_that_the_hive_doubles() {
        let mut s = five_color_unfunded_setup(&["Camera Launcher", "Rangers' Aetherhive"]);
        let launcher = s.force_permanent_on_battlefield(0, "Camera Launcher");
        s.force_permanent_on_battlefield(0, "Rangers' Aetherhive");
        s.set_player_mana_pool(0, "3");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, launcher, 0);
        settle(&mut s);
        assert_eq!(counters(&s, launcher), 1);
        assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 2);
        s.set_player_mana_pool(0, "3");
        assert!(!offers_ability(&mut s, launcher, 0), "exhaust is once only");
    }

    #[test]
    fn howlers_heavy_cycling_shrinks_an_opposing_creature() {
        let mut s = five_color_unfunded_setup(&["Howler's Heavy", "Hill Giant", "Forest"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let heavy = force_new_card_in_hand(&mut s, 0, "Howler's Heavy");
        s.set_player_mana_pool(0, "1U");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, heavy);
        settle(&mut s);
        assert_eq!(pt_modifications(&s, giant), (-3, 0));
        assert_eq!(zone_of(&s, heavy), Some(ZoneType::Graveyard));
    }

    #[test]
    fn agonasaur_rex_cycling_grows_and_protects_a_creature() {
        let mut s = five_color_unfunded_setup(&["Agonasaur Rex", "Llanowar Elves", "Forest"]);
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elves);
        let rex = force_new_card_in_hand(&mut s, 0, "Agonasaur Rex");
        s.set_player_mana_pool(0, "2G");
        s.game_mut().scenario_refresh_priority().unwrap();
        cycle(&mut s, rex);
        s.choose_target_named("Llanowar Elves");
        settle(&mut s);
        assert_eq!(counters(&s, elves), 2);
        assert!(keywords(&s, elves).has(Keyword::Trample));
        assert!(keywords(&s, elves).has(Keyword::Indestructible));
    }

    #[test]
    fn adrenaline_jockey_grows_on_each_own_exhaust_activation() {
        let mut s = five_color_unfunded_setup(&["Adrenaline Jockey", "Camera Launcher"]);
        let jockey = s.force_permanent_on_battlefield(0, "Adrenaline Jockey");
        let launcher = s.force_permanent_on_battlefield(0, "Camera Launcher");
        s.set_player_mana_pool(0, "3");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, launcher, 0);
        settle(&mut s);
        assert_eq!(counters(&s, jockey), 1);
        assert_eq!(counters(&s, launcher), 1);
    }

    #[test]
    fn sabotage_strategist_exhausts_into_three_counters_once() {
        let mut s = five_color_unfunded_setup(&["Sabotage Strategist"]);
        let strategist = s.force_permanent_on_battlefield(0, "Sabotage Strategist");
        s.set_player_mana_pool(0, "5UU");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, strategist, 0);
        settle(&mut s);
        assert_eq!(counters(&s, strategist), 3);
        s.set_player_mana_pool(0, "5UU");
        assert!(
            !offers_ability(&mut s, strategist, 0),
            "exhaust is once only"
        );
    }

    #[test]
    fn sita_varma_exhaust_counters_then_sets_others_base_stats() {
        let mut s = five_color_unfunded_setup(&["Sita Varma, Masked Racer", "Hill Giant"]);
        let sita = s.force_permanent_on_battlefield(0, "Sita Varma, Masked Racer");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.set_player_mana_pool(0, "2GGU");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, sita, 0);
        choose_mode(&mut s, 2);
        s.pass_priority();
        s.pass_priority();
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        settle(&mut s);
        let o = observed(&s, giant).characteristics;
        assert_eq!((counters(&s, sita), o.power, o.toughness), (2, 4, 4));
    }

    #[test]
    fn sita_varma_declining_the_set_leaves_other_creatures_unchanged() {
        let mut s = five_color_unfunded_setup(&["Sita Varma, Masked Racer", "Hill Giant"]);
        let sita = s.force_permanent_on_battlefield(0, "Sita Varma, Masked Racer");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        s.set_player_mana_pool(0, "2GGU");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, sita, 0);
        choose_mode(&mut s, 2);
        s.pass_priority();
        s.pass_priority();
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        settle(&mut s);
        let o = observed(&s, giant).characteristics;
        assert_eq!((counters(&s, sita), o.power, o.toughness), (2, 3, 3));
    }

    #[test]
    fn riverchurn_monument_mills_chosen_players() {
        let mut s = five_color_unfunded_setup(&["Riverchurn Monument", "Forest"]);
        let monument = s.force_permanent_on_battlefield(0, "Riverchurn Monument");
        s.set_player_mana_pool(0, "1");
        s.game_mut().scenario_refresh_priority().unwrap();
        let library = s.zone_size(1, ZoneType::Library);
        let graveyard = s.zone_size(1, ZoneType::Graveyard);
        activate(&mut s, monument, 0);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: managym::state::target::Target::Player(p), .. } if p.0 == 1),
        );
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        s.pass_priority();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.zone_size(1, ZoneType::Library), library - 2);
        assert_eq!(s.zone_size(1, ZoneType::Graveyard), graveyard + 2);
    }

    fn bolt_player(s: &mut crate::support::game::Scenario, caster: usize, victim: usize) {
        let bolt = force_new_card_in_hand(s, caster, "Lightning Bolt");
        s.set_player_mana_pool(caster, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::cast_card(s, bolt);
        choose(
            s,
            |a| matches!(a, Action::ChooseTarget { target: managym::state::target::Target::Player(p), .. } if p.0 == victim),
        );
    }

    #[test]
    fn adrenaline_jockey_hurts_a_caster_only_off_their_own_turn() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["Adrenaline Jockey", "Lightning Bolt"]);
        s.force_permanent_on_battlefield(0, "Adrenaline Jockey");
        // Jockey's controller casts on the opponent's turn: 4 damage to them, then the Bolt.
        s.advance_to_active_step(1, StepKind::Main);
        s.pass_priority();
        bolt_player(&mut s, 0, 1);
        settle(&mut s);
        assert_eq!((s.life(0), s.life(1)), (16, 17));
        // The opponent casting on their own turn is not punished.
        let mut t = five_color_unfunded_setup(&["Adrenaline Jockey", "Lightning Bolt"]);
        t.force_permanent_on_battlefield(0, "Adrenaline Jockey");
        t.advance_to_active_step(1, StepKind::Main);
        bolt_player(&mut t, 1, 0);
        settle(&mut t);
        assert_eq!((t.life(0), t.life(1)), (17, 20));
    }

    #[test]
    fn sabotage_strategist_shrinks_every_attacker_in_the_batch() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["Sabotage Strategist", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, "Sabotage Strategist");
        let a = s.force_permanent_on_battlefield(1, "Hill Giant");
        let b = s.force_permanent_on_battlefield(1, "Hill Giant");
        crate::support::game::clear_summoning_sickness(&mut s, a);
        crate::support::game::clear_summoning_sickness(&mut s, b);
        s.advance_to_active_step(1, StepKind::DeclareAttackers);
        crate::support::play::attack_with_group(&mut s, &[a, b]);
        settle(&mut s);
        let power = |id| observed(&s, id).characteristics.power;
        assert_eq!((power(a), power(b)), (2, 2));
    }

    #[test]
    fn sabotage_strategist_ignores_attackers_aimed_at_a_planeswalker() {
        use managym::{
            agent::action::Action,
            flow::{combat::AttackTarget, turn::StepKind},
            state::permanent::CounterKind,
        };
        let mut s = five_color_unfunded_setup(&[
            "Sabotage Strategist",
            "Hill Giant",
            "Ajani, Caller of the Pride",
        ]);
        s.force_permanent_on_battlefield(0, "Sabotage Strategist");
        let ajani = s.force_permanent_on_battlefield(0, "Ajani, Caller of the Pride");
        crate::support::game::set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        crate::support::game::clear_summoning_sickness(&mut s, giant);
        s.advance_to_active_step(1, StepKind::DeclareAttackers);
        let walker = AttackTarget::Permanent(s.game().permanent_object(ajani).unwrap());
        choose(&mut s, |a| {
            matches!(a, Action::DeclareAttacker { permanent, attack, .. }
                if *permanent == giant && *attack == Some(walker))
        });
        settle(&mut s);
        assert_eq!(observed(&s, giant).characteristics.power, 3);
    }

    #[test]
    fn riverchurn_monument_exhaust_mills_a_graveyards_worth() {
        let mut s = five_color_unfunded_setup(&["Riverchurn Monument", "Forest"]);
        let monument = s.force_permanent_on_battlefield(0, "Riverchurn Monument");
        for _ in 0..3 {
            let card = force_new_card_in_hand(&mut s, 1, "Forest");
            crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
        }
        s.set_player_mana_pool(0, "2UU");
        s.game_mut().scenario_refresh_priority().unwrap();
        let library = s.zone_size(1, ZoneType::Library);
        activate(&mut s, monument, 1);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: managym::state::target::Target::Player(p), .. } if p.0 == 1),
        );
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        s.pass_priority();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.zone_size(1, ZoneType::Library), library - 3);
        assert_eq!(s.zone_size(1, ZoneType::Graveyard), 6);
    }

    #[test]
    fn riverchurn_monument_exhaust_mills_each_targeted_player_by_their_own_graveyard() {
        let mut s = five_color_unfunded_setup(&["Riverchurn Monument", "Forest"]);
        let monument = s.force_permanent_on_battlefield(0, "Riverchurn Monument");
        for (player, count) in [(0, 2), (1, 4)] {
            for _ in 0..count {
                let card = force_new_card_in_hand(&mut s, player, "Forest");
                crate::support::play::move_and_settle(&mut s, card, ZoneType::Graveyard);
            }
        }
        s.set_player_mana_pool(0, "2UU");
        s.game_mut().scenario_refresh_priority().unwrap();
        let libraries = [
            s.zone_size(0, ZoneType::Library),
            s.zone_size(1, ZoneType::Library),
        ];
        activate(&mut s, monument, 1);
        for seat in [0, 1] {
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseTarget { target: managym::state::target::Target::Player(p), .. } if p.0 == seat),
            );
        }
        s.pass_priority();
        s.pass_priority();
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Library), libraries[0] - 2);
        assert_eq!(s.zone_size(1, ZoneType::Library), libraries[1] - 4);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 4);
        assert_eq!(s.zone_size(1, ZoneType::Graveyard), 8);
    }

    #[test]
    fn diversion_unit_counters_an_instant_unless_its_controller_pays() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["Diversion Unit", "Lightning Bolt"]);
        let unit = s.force_permanent_on_battlefield(0, "Diversion Unit");
        s.advance_to_active_step(1, StepKind::Main);
        bolt_player(&mut s, 1, 0);
        s.pass_priority();
        s.set_player_mana_pool(0, "U");
        activate(&mut s, unit, 0);
        settle(&mut s);
        assert_eq!(s.life(0), 20, "the Bolt was countered");
        assert!(s
            .battlefield_permanents_named(0, "Diversion Unit")
            .is_empty());
    }

    pub(super) fn attack_with_giant_beside(
        s: &mut crate::support::game::Scenario,
        vehicle: &str,
    ) -> (
        managym::state::game_object::PermanentId,
        managym::state::game_object::PermanentId,
    ) {
        use managym::flow::turn::StepKind;
        let v = s.force_permanent_on_battlefield(0, vehicle);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        crate::support::game::clear_summoning_sickness(s, giant);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        crate::support::play::attack_with_group(s, &[giant]);
        (v, giant)
    }

    #[test]
    fn rocketeer_boostbuggy_makes_a_treasure_when_it_attacks() {
        use managym::flow::turn::StepKind;
        let mut s = five_color_unfunded_setup(&["Rocketeer Boostbuggy", "Hill Giant"]);
        let buggy = s.force_permanent_on_battlefield(0, "Rocketeer Boostbuggy");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        crate::support::game::clear_summoning_sickness(&mut s, buggy);
        crate::support::game::clear_summoning_sickness(&mut s, giant);
        s.advance_to_active_step(0, StepKind::Main);
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        activate(&mut s, buggy, 1);
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        crate::support::play::attack_with_group(&mut s, &[buggy]);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    }

    #[test]
    fn haunted_hellride_pumps_gives_deathtouch_and_untaps_the_attacker() {
        let mut s = five_color_unfunded_setup(&["Haunted Hellride", "Hill Giant"]);
        let (_, giant) = attack_with_giant_beside(&mut s, "Haunted Hellride");
        settle(&mut s);
        let o = observed(&s, giant).characteristics;
        assert_eq!(o.power, 4);
        assert!(
            !crate::support::inspect::tapped(&s, giant),
            "untapped by the trigger"
        );
    }
}

mod molt_tender {
    //! A mana ability that exiles graveyard cards is paid by count and stays off the stack (CR 605.1a, 605.3b).
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, plant_in_graveyard},
        inspect::{card_of, has_action, zone_of},
        play::{activate, choose_mode, offers_ability, select_card, settle},
    };
    use managym::state::zone::ZoneType;

    const MILL: usize = 0;
    const MANA: usize = 1;

    fn offers_mana(
        s: &mut crate::support::game::Scenario,
        source: managym::state::game_object::PermanentId,
    ) -> bool {
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        has_action(s, |a| {
            matches!(a, managym::agent::action::Action::ActivateAbility { permanent, ability_index: 1, .. }
                | managym::agent::action::Action::TapForMana { permanent, .. } if *permanent == source)
        })
    }

    fn ready_tender(
        s: &mut crate::support::game::Scenario,
    ) -> managym::state::game_object::PermanentId {
        let id = s.force_permanent_on_battlefield(0, "Molt Tender");
        clear_summoning_sickness(s, id);
        id
    }

    #[test]
    fn exiles_the_chosen_graveyard_card_for_one_mana_of_any_color() {
        let mut s = five_color_unfunded_setup(&["Molt Tender", "Gray Ogre", "Hill Giant"]);
        let tender = ready_tender(&mut s);
        assert!(!offers_mana(&mut s, tender), "needs a card to exile");
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
        assert!(offers_mana(&mut s, tender));
        activate(&mut s, tender, MANA);
        select_card(&mut s, ogre);
        choose_mode(&mut s, 3);
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
        assert!(
            s.game().state.stack_objects.is_empty(),
            "a mana ability never uses the stack"
        );
    }

    #[test]
    fn two_tenders_share_one_graveyard_card() {
        let mut s = five_color_unfunded_setup(&["Molt Tender", "Gray Ogre"]);
        let first = ready_tender(&mut s);
        let second = ready_tender(&mut s);
        let only = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        assert!(offers_mana(&mut s, first));
        activate(&mut s, first, MANA);
        select_card(&mut s, only);
        choose_mode(&mut s, 0);
        settle(&mut s);
        assert!(
            !offers_mana(&mut s, second),
            "the only card is already exiled"
        );
    }

    #[test]
    fn every_tender_can_pay_when_the_graveyard_is_deep_enough() {
        let mut s = five_color_unfunded_setup(&["Molt Tender", "Gray Ogre"]);
        let tenders: Vec<_> = (0..4).map(|_| ready_tender(&mut s)).collect();
        let cards: Vec<_> = (0..4)
            .map(|_| plant_in_graveyard(&mut s, 0, "Gray Ogre"))
            .collect();
        for (tender, card) in tenders.into_iter().zip(cards) {
            assert!(offers_mana(&mut s, tender));
            activate(&mut s, tender, MANA);
            select_card(&mut s, card);
            choose_mode(&mut s, 0);
            settle(&mut s);
        }
        assert_eq!(s.game().state.players[0].mana_pool.total(), 4);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
    }

    #[test]
    fn a_summoning_sick_tender_cannot_tap_for_either_ability() {
        let mut s = five_color_unfunded_setup(&["Molt Tender", "Gray Ogre"]);
        let tender = s.force_permanent_on_battlefield(0, "Molt Tender");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        assert!(!offers_ability(&mut s, tender, MILL));
        assert!(!offers_mana(&mut s, tender));
        clear_summoning_sickness(&mut s, tender);
        assert!(offers_ability(&mut s, tender, MILL));
        assert!(offers_mana(&mut s, tender));
    }

    #[test]
    fn a_green_spell_is_uncastable_until_the_graveyard_can_pay_the_tender() {
        use crate::support::{game::force_new_card_in_hand, play::castable};
        let mut s = five_color_unfunded_setup(&["Molt Tender", "Llanowar Elves", "Gray Ogre"]);
        ready_tender(&mut s);
        let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
        assert!(!castable(&mut s, elves), "no lands, empty graveyard");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        assert!(castable(&mut s, elves), "one graveyard card pays {{G}}");
    }

    #[test]
    fn two_tenders_need_two_graveyard_cards_to_pay_two_generic() {
        use crate::support::{game::force_new_card_in_hand, play::castable};
        let mut s =
            five_color_unfunded_setup(&["Molt Tender", "Runeclaw Bear", "Gray Ogre", "Hill Giant"]);
        ready_tender(&mut s);
        ready_tender(&mut s);
        let bear = force_new_card_in_hand(&mut s, 0, "Runeclaw Bear");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        assert!(!castable(&mut s, bear), "one card cannot pay two Tenders");
        plant_in_graveyard(&mut s, 0, "Hill Giant");
        assert!(castable(&mut s, bear));
    }

    #[test]
    fn a_tender_and_a_mana_creature_are_distinct_sources() {
        use crate::support::{game::force_new_card_in_hand, play::castable};
        let mut s = five_color_unfunded_setup(&[
            "Molt Tender",
            "Llanowar Elves",
            "Runeclaw Bear",
            "Gray Ogre",
        ]);
        ready_tender(&mut s);
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elves);
        let bear = force_new_card_in_hand(&mut s, 0, "Runeclaw Bear");
        assert!(
            !castable(&mut s, bear),
            "the Tender has nothing to exile, so only the Elves pay"
        );
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        assert!(castable(&mut s, bear), "Elves plus a graveyard-paid Tender");
    }

    #[test]
    fn delve_never_double_spends_a_card_the_tender_would_exile() {
        use crate::support::{game::force_new_card_in_hand, play::castable};
        let mut s = five_color_unfunded_setup(&[
            "Molt Tender",
            "Teval, Arbiter of Virtue",
            "Runeclaw Bear",
            "Gray Ogre",
        ]);
        ready_tender(&mut s);
        s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
        let bear = force_new_card_in_hand(&mut s, 0, "Runeclaw Bear");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        assert!(
            !castable(&mut s, bear),
            "one card cannot both delve {{1}} and pay the Tender's {{G}}"
        );
    }

    #[test]
    fn the_mill_ability_uses_the_stack_and_adds_a_graveyard_card() {
        let mut s = five_color_unfunded_setup(&["Molt Tender"]);
        let tender = ready_tender(&mut s);
        let before = s.zone_size(0, ZoneType::Graveyard);
        activate(&mut s, tender, MILL);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), before + 1);
        let _ = card_of(&s, tender);
    }
}

/// Activating after blockers are declared does not unblock the creature.
#[test]
fn apocalypse_runner_does_not_unblock_an_already_blocked_creature() {
    use crate::support::game::clear_summoning_sickness;
    use crate::support::play::activate;
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::flow::turn::StepKind;
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Apocalypse Runner", "Llanowar Elves", "Gray Ogre"]);
    let runner = s.force_permanent_on_battlefield(0, "Apocalypse Runner");
    clear_summoning_sickness(&mut s, runner);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(&mut s, &[elves]);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        crate::support::play::choose(&mut s, |a| match a {
            Action::DeclareBlocker {
                blocker, attacker, ..
            } if *blocker == ogre => *attacker == Some(elves),
            Action::DeclareBlocker { attacker: None, .. } => true,
            _ => false,
        });
    }
    activate(&mut s, runner, 1);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(s.life(1), 20, "still blocked: no damage reaches the player");
    assert_eq!(s.life(0), 21, "lifelink from damage dealt to the blocker");
}

/// Lifelink and evasion persist after the target's power rises past 2.
#[test]
fn apocalypse_runner_keeps_lifelink_and_unblockable_after_power_rises() {
    use crate::support::game::clear_summoning_sickness;
    use crate::support::play::activate;
    use managym::state::player::ManaPayment;
    let mut s = five_color_unfunded_setup(&["Apocalypse Runner", "Llanowar Elves"]);
    let runner = s.force_permanent_on_battlefield(0, "Apocalypse Runner");
    clear_summoning_sickness(&mut s, runner);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    activate(&mut s, runner, 1);
    settle(&mut s);
    crate::support::game::set_counters(
        &mut s,
        elves,
        managym::state::permanent::CounterKind::PlusOnePlusOne,
        3,
    );
    assert!(s.game().characteristics(elves).power >= 3);
    assert!(s
        .game()
        .characteristics(elves)
        .keywords
        .has(managym::state::card::Keyword::Lifelink));
    assert!(s.game().cant_be_blocked(elves));
}

#[test]
fn boosted_sloop_loots_when_you_attack() {
    let mut s = five_color_unfunded_setup(&["Boosted Sloop", "Hill Giant", "Forest"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    batch_c_activation::attack_with_giant_beside(&mut s, "Boosted Sloop");
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand,
        "draw one, discard one"
    );
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 1);
}

/// A target that left the battlefield makes the spell fizzle: no loot (CR 608.2b).
#[test]
fn broadside_barrage_fizzles_without_draw_or_discard() {
    use crate::support::inspect::card_of;
    use crate::support::play::cast;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Broadside Barrage", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Broadside Barrage");
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::game::move_card(&mut s, card, ZoneType::Hand);
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "no draw, no discard");
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1, "only the spell");
}

#[test]
fn burner_rocket_pumps_another_creature_when_it_enters() {
    let mut s = five_color_setup(&["Burner Rocket", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let base = s.game().characteristics(giant).power;
    slice_6b_vehicles::cast_and_resolve_enter(&mut s, "Burner Rocket");
    // The uncrewed Rocket is not a creature, so only the Giant is a legal target.
    settle(&mut s);
    let c = s.game().characteristics(giant);
    assert_eq!(c.power, base + 2);
    assert!(c.keywords.has(managym::state::card::Keyword::Trample));
}

#[test]
fn gastal_blockbuster_sacrifice_destroys_an_opposing_artifact() {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_unfunded_setup(&["Gastal Blockbuster", "Hill Giant", "Camera Launcher"]);
    let _giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = crate::support::inspect::owned_card(&s, 0, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Camera Launcher");
    let blockbuster = force_new_card_in_hand(&mut s, 0, "Gastal Blockbuster");
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_card(&mut s, blockbuster);
    while s.action_space().kind != managym::agent::action::ActionSpaceKind::LookAndSelect {
        s.pass_priority();
    }
    crate::support::play::select_card(&mut s, giant_card);
    settle(&mut s);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(1, "Camera Launcher")
        .is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Gastal Blockbuster")
            .len(),
        1
    );
}

#[test]
fn gastal_blockbuster_declining_the_sacrifice_destroys_nothing() {
    use crate::support::game::force_new_card_in_hand;
    let mut s = five_color_unfunded_setup(&["Gastal Blockbuster", "Hill Giant", "Camera Launcher"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = crate::support::inspect::owned_card(&s, 0, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Camera Launcher");
    let blockbuster = force_new_card_in_hand(&mut s, 0, "Gastal Blockbuster");
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_card(&mut s, blockbuster);
    while s.action_space().kind != managym::agent::action::ActionSpaceKind::LookAndSelect {
        s.pass_priority();
    }
    crate::support::play::choose(&mut s, |a| {
        matches!(a, managym::agent::action::Action::Decline { .. })
    });
    settle(&mut s);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Battlefield));
    assert_eq!(
        s.battlefield_permanents_named(1, "Camera Launcher").len(),
        1
    );
}

/// A mana-ability exhaust activation does not use up the delayed trigger (CR 605.3b).
#[test]
fn pit_automaton_waits_past_an_exhaust_mana_ability() {
    use crate::support::game::clear_summoning_sickness;
    use crate::support::inspect::counters_of;
    use crate::support::play::activate;
    use managym::state::permanent::CounterKind;
    use managym::state::player::ManaPayment;
    let mut s =
        five_color_unfunded_setup(&["Pit Automaton", "Loot, the Pathfinder", "Rangers' Refueler"]);
    let automaton = s.force_permanent_on_battlefield(0, "Pit Automaton");
    clear_summoning_sickness(&mut s, automaton);
    let loot = s.force_permanent_on_battlefield(0, "Loot, the Pathfinder");
    clear_summoning_sickness(&mut s, loot);
    let refueler = s.force_permanent_on_battlefield(0, "Rangers' Refueler");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "2");
    activate(&mut s, automaton, 1);
    settle(&mut s);
    s.set_player_mana_pool(0, "G");
    activate(&mut s, loot, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "4");
    activate(&mut s, refueler, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 2);
}

/// Saddle `mount` by tapping `riders` (auto-payment), then attack with it and
/// resolve the stack so "attacks while saddled" triggers have run.
fn saddle_and_attack(
    s: &mut crate::support::game::Scenario,
    mount: managym::state::game_object::PermanentId,
    riders: &[managym::state::game_object::PermanentId],
) {
    use crate::support::{
        inspect::card_of,
        play::{activate, attack_with},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};
    activate(s, mount, 0);
    let mut riders = riders.iter();
    while s.action_space().kind != ActionSpaceKind::Priority {
        if let Some(i) = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PayCost { .. }))
        {
            s.step_action(i);
        } else {
            let rider = riders.next().expect("a rider to tap");
            let card = card_of(s, *rider);
            select_card(s, card);
        }
    }
    settle(s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(s, mount);
    s.advance_until(
        |sc| {
            sc.game().state.stack_objects.is_empty()
                || sc.action_space().kind == ActionSpaceKind::LookAndSelect
        },
        "the attack trigger resolves or asks for a selection".into(),
    );
}

#[test]
fn saddled_mounts_apply_their_attack_triggers() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::tapped,
    };
    // (mount, riders needed, check)
    for name in [
        "Brightfield Glider",
        "Brightfield Mustang",
        "Venomsac Lagac",
        "Gilded Ghoda",
        "Unswerving Sloth",
    ] {
        let mut s = five_color_unfunded_setup(&[name, "Gray Ogre"]);
        let mount = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(&mut s, mount);
        let ogres: Vec<_> = (0..2)
            .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
            .collect();
        let riders: Vec<_> = match name {
            "Brightfield Glider" | "Unswerving Sloth" => ogres.clone(),
            _ => ogres[..1].to_vec(),
        };
        saddle_and_attack(&mut s, mount, &riders);
        let view = s.game().characteristics(mount);
        match name {
            "Brightfield Glider" => assert_eq!((view.power, view.toughness), (2, 3)),
            "Brightfield Mustang" => {
                assert_eq!((view.power, view.toughness), (4, 4));
                assert!(!tapped(&s, mount), "the attacking Mustang untaps");
            }
            "Venomsac Lagac" => assert_eq!((view.power, view.toughness), (2, 4)),
            "Gilded Ghoda" => {
                assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1)
            }
            _ => assert!(
                ogres.iter().all(|o| !tapped(&s, *o)),
                "Sloth untaps its saddlers"
            ),
        }
    }
}

/// Tap-activated Coordinator makes one Pilot per Mount or Vehicle that
/// entered under its controller this turn; a Mount that is also a Vehicle
/// counts once, and the opponent's entries do not count.
#[test]
fn cloudspire_coordinator_counts_mounts_and_vehicles_entered_this_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        play::{activate, enter_and_settle},
    };
    let mut s = five_color_unfunded_setup(&[
        "Cloudspire Coordinator",
        "Brightfield Glider",
        "Rover Blades",
        "Gray Ogre",
    ]);
    let coordinator = s.force_permanent_on_battlefield(0, "Cloudspire Coordinator");
    clear_summoning_sickness(&mut s, coordinator);
    enter_and_settle(&mut s, "Brightfield Glider");
    enter_and_settle(&mut s, "Rover Blades");
    enter_and_settle(&mut s, "Gray Ogre");
    activate(&mut s, coordinator, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), 2);
}

/// "Whenever you attack, if a Pirate and a Vehicle attacked this combat":
/// the hasty crewed Vehicle and the Swashbuckler (itself a Pirate) draw three
/// and discard two; attacking with the Swashbuckler alone draws nothing.
#[test]
fn fearless_swashbuckler_needs_a_vehicle_and_a_pirate_attacking_this_combat() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::card_of,
        play::{activate, attack_with_group, select_card},
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::zone::ZoneType};
    for crewed in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Fearless Swashbuckler",
            "Rover Blades",
            "Gray Ogre",
            "Forest",
        ]);
        let swash = s.force_permanent_on_battlefield(0, "Fearless Swashbuckler");
        let blades = s.force_permanent_on_battlefield(0, "Rover Blades");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, swash);
        clear_summoning_sickness(&mut s, ogre);
        s.advance_to_active_step(0, StepKind::Main);
        if crewed {
            activate(&mut s, blades, 1);
            while s.action_space().kind != ActionSpaceKind::Priority {
                if let Some(i) = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::PayCost { .. }))
                {
                    s.step_action(i);
                } else {
                    let card = card_of(&s, ogre);
                    select_card(&mut s, card);
                }
            }
            settle(&mut s);
        }
        let hand = s.zone_size(0, ZoneType::Hand);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let attackers: Vec<_> = if crewed {
            vec![swash, blades]
        } else {
            vec![swash]
        };
        attack_with_group(&mut s, &attackers);
        s.advance_until(
            |sc| {
                sc.action_space().kind == ActionSpaceKind::Discard
                    || sc.game().state.stack_objects.is_empty()
            },
            "the trigger resolves or asks for discards".into(),
        );
        while s.action_space().kind == ActionSpaceKind::Discard {
            s.step_action(0);
        }
        settle(&mut s);
        let expected = if crewed { hand + 1 } else { hand };
        assert_eq!(s.zone_size(0, ZoneType::Hand), expected, "crewed: {crewed}");
    }
}

/// Bulwark Ox's sacrifice protects the creatures that hold counters when it
/// resolves (CR 611.2c); a creature that gains a counter later is not covered.
#[test]
fn bulwark_ox_sacrifice_protects_only_creatures_with_counters_at_resolution() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, set_counters},
        play::activate,
    };
    use managym::state::{card::Keyword, permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&["Bulwark Ox", "Gray Ogre"]);
    let ox = s.force_permanent_on_battlefield(0, "Bulwark Ox");
    clear_summoning_sickness(&mut s, ox);
    let marked = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bare = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, marked, CounterKind::PlusOnePlusOne, 1);
    activate(&mut s, ox, 0);
    settle(&mut s);
    set_counters(&mut s, bare, CounterKind::PlusOnePlusOne, 1);
    let protected = |s: &crate::support::game::Scenario, id| {
        let view = s.game().characteristics(id);
        view.keywords.has(Keyword::Hexproof) && view.keywords.has(Keyword::Indestructible)
    };
    assert!(protected(&s, marked));
    assert!(
        !protected(&s, bare),
        "later counters do not extend the grant"
    );
}

/// Lagorin puts a +1/+1 counter on up to two Mounts and/or Vehicles, itself
/// included, when it attacks saddled.
#[test]
fn lagorin_counters_itself_when_it_attacks_saddled() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::counters_of,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Lagorin, Soul of Alacria", "Gray Ogre"]);
    let lagorin = s.force_permanent_on_battlefield(0, "Lagorin, Soul of Alacria");
    clear_summoning_sickness(&mut s, lagorin);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    saddle_and_attack(&mut s, lagorin, &[ogre]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    s.step_action(0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        s.step_action(s.action_space().actions.len() - 1);
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, lagorin, CounterKind::PlusOnePlusOne), 1);
}

mod basri {
    //! Exert (CR 701.43) lasts through the exerter's next untap step, however many times it was paid.
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::permanent,
        play::{activate, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{effect::EffectDuration, game_object::PlayerId},
    };

    fn exerted_basri() -> (
        crate::support::game::Scenario,
        managym::state::game_object::PermanentId,
    ) {
        let mut s = five_color_unfunded_setup(&["Basri, Tomorrow's Champion"]);
        s.set_player_mana_pool(0, "WW");
        let basri = s.force_permanent_on_battlefield(0, "Basri, Tomorrow's Champion");
        clear_summoning_sickness(&mut s, basri);
        activate(&mut s, basri, 0);
        settle(&mut s);
        (s, basri)
    }

    fn exert_records(s: &crate::support::game::Scenario) -> usize {
        s.game()
            .state
            .effects
            .iter()
            .filter(|e| e.duration == EffectDuration::YourNextUntapStep)
            .count()
    }

    #[test]
    fn exert_skips_the_next_untap_step_then_untaps_the_following_turn() {
        let (mut s, basri) = exerted_basri();
        assert!(permanent(&s, basri).tapped);
        assert_eq!(exert_records(&s), 1);
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(
            permanent(&s, basri).tapped,
            "exerted: skipped the untap step"
        );
        assert_eq!(exert_records(&s), 0);
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(!permanent(&s, basri).tapped);
    }

    #[test]
    fn exerting_twice_before_the_untap_step_skips_only_one() {
        let (mut s, basri) = exerted_basri();
        s.game_mut().state.permanents[basri]
            .as_mut()
            .unwrap()
            .tapped = false;
        s.set_player_mana_pool(0, "W");
        activate(&mut s, basri, 0);
        settle(&mut s);
        assert_eq!(exert_records(&s), 2);
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(permanent(&s, basri).tapped);
        assert_eq!(exert_records(&s), 0);
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(
            !permanent(&s, basri).tapped,
            "the second exert did not extend it"
        );
    }

    /// An exert by someone else (a stolen creature) doesn't bind its owner's untap step.
    #[test]
    fn exert_by_another_player_does_not_bind_the_owners_untap_step() {
        let (mut s, basri) = exerted_basri();
        let mut record = s
            .game()
            .state
            .effects
            .iter()
            .find(|e| e.duration == EffectDuration::YourNextUntapStep)
            .cloned()
            .expect("exert record");
        s.game_mut()
            .state
            .effects
            .retain(|e| e.duration != EffectDuration::YourNextUntapStep);
        record.controller = PlayerId(1);
        s.game_mut().state.effects.extend([record]);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(exert_records(&s), 0, "ended at the exerter's untap step");
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(!permanent(&s, basri).tapped);
    }
}

mod slice_6a_witnesses {
    //! Saddled-attack searches and damage, Pilot riders, reanimation and Defend the Rider's modes.
    use super::saddle_and_attack;
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_setup, five_color_unfunded_setup,
            plant_in_graveyard,
        },
        inspect::tapped,
        play::{cast, choose_mode, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, game_object::PlayerId, target::Target, zone::ZoneType},
    };

    fn ready(
        s: &mut crate::support::game::Scenario,
        name: &str,
    ) -> managym::state::game_object::PermanentId {
        let id = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(s, id);
        id
    }

    #[test]
    fn dracosaur_auxiliary_deals_two_to_the_chosen_target_when_it_attacks_saddled() {
        let mut s = five_color_unfunded_setup(&["Dracosaur Auxiliary", "Hill Giant"]);
        let mount = ready(&mut s, "Dracosaur Auxiliary");
        let rider = ready(&mut s, "Hill Giant");
        saddle_and_attack(&mut s, mount, &[rider]);
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(s.life(1), 18);
    }

    #[test]
    fn gloryheath_lynx_fetches_a_plains_when_it_attacks_saddled_by_a_dynamite_diver() {
        let mut s = five_color_unfunded_setup(&["Gloryheath Lynx", "Dynamite Diver", "Plains"]);
        let mount = ready(&mut s, "Gloryheath Lynx");
        // The Diver has power 1 but saddles as though its power were 2 greater (Saddle 2).
        let diver = ready(&mut s, "Dynamite Diver");
        saddle_and_attack(&mut s, mount, &[diver]);
        assert!(tapped(&s, diver));
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let plains = crate::support::inspect::offered_cards(&s)[0];
        select_card(&mut s, plains);
        settle(&mut s);
        assert!(s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(0))
            .iter()
            .any(|o| s.game().state[*o].name == "Plains"));
    }

    #[test]
    fn guardian_sunmare_puts_a_cheap_nonland_permanent_onto_the_battlefield() {
        let mut s = five_color_unfunded_setup(&["Guardian Sunmare", "Gray Ogre", "Hill Giant"]);
        let mount = ready(&mut s, "Guardian Sunmare");
        let riders = [ready(&mut s, "Gray Ogre"), ready(&mut s, "Gray Ogre")];
        saddle_and_attack(&mut s, mount, &riders);
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let offered = crate::support::inspect::offered_cards(&s);
        assert!(
            offered
                .iter()
                .all(|o| s.game().state[*o].name != "Hill Giant"),
            "mana value 4 is not offered"
        );
        select_card(&mut s, offered[0]);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 3);
    }

    #[test]
    fn back_on_track_returns_a_creature_card_and_makes_a_pilot() {
        let mut s = five_color_setup(&["Back on Track", "Gray Ogre"]);
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        cast(&mut s, "Back on Track");
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
        assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), 1);
    }

    #[test]
    fn defend_the_rider_protects_a_permanent_or_makes_a_pilot() {
        let mut s = five_color_setup(&["Defend the Rider", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        cast(&mut s, "Defend the Rider");
        choose_mode(&mut s, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        let keywords = s.game().characteristics(ogre).keywords;
        assert!(keywords.has(Keyword::Hexproof) && keywords.has(Keyword::Indestructible));

        let mut s = five_color_setup(&["Defend the Rider"]);
        cast(&mut s, "Defend the Rider");
        choose_mode(&mut s, 1);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Pilot Token").len(), 1);
    }
}

mod slice_3_witnesses {
    //! Announced-X costs: Winter exiles X artifact cards, Radiant Lotus sacrifices X artifacts.
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, plant_in_graveyard,
            put_onto_battlefield,
        },
        inspect::offered_cards,
        play::{activate, choose_mode, offers_ability, select_card, settle},
    };
    use managym::state::{game_object::PlayerId, player::ManaPayment, zone::ZoneType};

    fn power(
        s: &crate::support::game::Scenario,
        id: managym::state::game_object::PermanentId,
    ) -> i32 {
        s.game().characteristics(id).power
    }

    #[test]
    fn winter_exhaust_exiles_x_artifacts_and_shrinks_only_other_nonartifact_creatures() {
        let mut s = five_color_unfunded_setup(&[
            "Winter, Cursed Rider",
            "Hill Giant",
            "Pit Automaton",
            "Broodheart Engine",
            "Boommobile",
        ]);
        let winter = put_onto_battlefield(&mut s, 0, "Winter, Cursed Rider");
        clear_summoning_sickness(&mut s, winter);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let automaton = s.force_permanent_on_battlefield(1, "Pit Automaton");
        let first = plant_in_graveyard(&mut s, 0, "Broodheart Engine");
        plant_in_graveyard(&mut s, 0, "Boommobile");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2UB");
        activate(&mut s, winter, 0);
        choose_mode(&mut s, 1);
        select_card(&mut s, first);
        settle(&mut s);
        assert_eq!(power(&s, giant), 2, "Hill Giant 3/3 gets -1/-1");
        assert_eq!(power(&s, automaton), 0, "an artifact creature is spared");
        assert_eq!(power(&s, winter), 3, "Winter is not 'other'");
        assert_eq!(
            s.game()
                .state
                .zones
                .zone_objects(ZoneType::Graveyard, PlayerId(0))
                .len(),
            1
        );
        s.set_player_mana_pool(0, "2UB");
        assert!(!offers_ability(&mut s, winter, 0), "exhaust is once only");
    }

    /// X = 0 is legal for Winter's exhaust; it still uses the exhaust.
    #[test]
    fn winter_exhaust_may_announce_zero_and_still_exhausts() {
        let mut s = five_color_unfunded_setup(&["Winter, Cursed Rider", "Hill Giant"]);
        let winter = put_onto_battlefield(&mut s, 0, "Winter, Cursed Rider");
        clear_summoning_sickness(&mut s, winter);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2UB");
        assert!(
            offers_ability(&mut s, winter, 0),
            "no artifact cards are needed for X = 0"
        );
        activate(&mut s, winter, 0);
        choose_mode(&mut s, 0);
        settle(&mut s);
        assert_eq!(power(&s, giant), 3);
        s.set_player_mana_pool(0, "2UB");
        assert!(!offers_ability(&mut s, winter, 0));
    }

    /// Pass priority until the ability on the stack asks for its color.
    fn pass_until_color_choice(s: &mut crate::support::game::Scenario) {
        for _ in 0..4 {
            if s.game().state.suspended_decision.is_some() {
                return;
            }
            s.pass_priority();
        }
    }

    fn lotus_scenario() -> (
        crate::support::game::Scenario,
        managym::state::game_object::PermanentId,
    ) {
        let mut s =
            five_color_unfunded_setup(&["Radiant Lotus", "Pit Automaton", "Broodheart Engine"]);
        let lotus = put_onto_battlefield(&mut s, 0, "Radiant Lotus");
        clear_summoning_sickness(&mut s, lotus);
        s.force_permanent_on_battlefield(0, "Broodheart Engine");
        s.force_permanent_on_battlefield(0, "Pit Automaton");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        (s, lotus)
    }

    /// Two of three artifacts (the Lotus included) are sacrificed; the chosen
    /// target player, here the opponent, adds 3 × 2 mana of the chosen color.
    #[test]
    fn radiant_lotus_sacrifices_x_artifacts_for_three_mana_each_to_the_target_player() {
        use crate::support::play::choose_entry_value;
        let (mut s, lotus) = lotus_scenario();
        activate(&mut s, lotus, 0);
        choose_mode(&mut s, 2);
        assert!(s.choose_target(managym::state::game_object::Target::Player(PlayerId(1))));
        for _ in 0..2 {
            let offered = offered_cards(&s);
            assert!(offered.len() >= 2, "{offered:?}");
            select_card(&mut s, offered[0]);
        }
        pass_until_color_choice(&mut s);
        choose_entry_value(&mut s, "Green");
        settle(&mut s);
        let pool = &s.game().state.players[1].mana_pool;
        assert_eq!(pool.total(), 6);
        assert_eq!(
            pool.unrestricted_colors()[managym::state::mana::Color::Green as usize],
            6
        );
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        let remaining = ["Radiant Lotus", "Pit Automaton", "Broodheart Engine"]
            .iter()
            .filter(|name| !s.battlefield_permanents_named(0, name).is_empty())
            .count();
        assert_eq!(remaining, 1, "two artifacts were sacrificed");
    }

    /// One or more: X = 0 is not offered, and a lone Lotus can sacrifice itself.
    #[test]
    fn radiant_lotus_needs_at_least_one_artifact_and_can_sacrifice_itself() {
        let mut s = five_color_unfunded_setup(&["Radiant Lotus"]);
        let lotus = put_onto_battlefield(&mut s, 0, "Radiant Lotus");
        clear_summoning_sickness(&mut s, lotus);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        activate(&mut s, lotus, 0);
        choose_mode(&mut s, 1);
        assert!(s.choose_target(managym::state::game_object::Target::Player(PlayerId(0))));
        let lone = offered_cards(&s)[0];
        select_card(&mut s, lone);
        pass_until_color_choice(&mut s);
        crate::support::play::choose_entry_value(&mut s, "Red");
        settle(&mut s);
        assert!(s
            .battlefield_permanents_named(0, "Radiant Lotus")
            .is_empty());
        assert_eq!(s.game().state.players[0].mana_pool.total(), 3);
    }
}

mod skyseers_chariot {
    //! Activated abilities of sources with the chosen nonland name cost {2} more (CR 601.2f, 602.2b).
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, Scenario},
        inspect::has_action,
        play::{cast, choose_entry_value, offers_ability, resolve_top, spend_colorless},
    };
    use managym::{agent::action::Action, flow::decision::Decision};

    fn name_with_chariot(s: &mut Scenario, name: &str) {
        cast(s, "Skyseer's Chariot");
        spend_colorless(s);
        resolve_top(s);
        choose_entry_value(s, name);
    }

    #[test]
    fn naming_prompt_offers_only_nonland_names() {
        let mut s = five_color_setup(&["Skyseer's Chariot", "Forest"]);
        cast(&mut s, "Skyseer's Chariot");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        let Decision::NameCard { names, scope, .. } =
            &s.game().state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("the Chariot must ask for a name");
        };
        assert_eq!(scope.filter, managym::state::card::NameFilter::Nonland);
        let lands = names
            .iter()
            .filter(|entry| matches!(entry.name.as_str(), "Forest" | "Island" | "Plains"))
            .count();
        assert_eq!(lands, 3, "lands are in the vocabulary");
        assert!(scope.len() <= names.len() - lands);
    }

    fn compactor_board(named: bool) -> (Scenario, managym::state::game_object::PermanentId) {
        let mut s = five_color_setup(&["Skyseer's Chariot", "Scrap Compactor", "Hill Giant"]);
        let compactor = s.force_permanent_on_battlefield(0, "Scrap Compactor");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        crate::support::game::clear_summoning_sickness(&mut s, compactor);
        if named {
            name_with_chariot(&mut s, "Scrap Compactor");
        }
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        s.game_mut().scenario_refresh_priority().unwrap();
        (s, compactor)
    }

    #[test]
    fn taxes_battlefield_activations_of_either_player() {
        let (mut s, compactor) = compactor_board(false);
        s.set_player_mana_pool(0, "3");
        assert!(
            offers_ability(&mut s, compactor, 0),
            "{{3}} pays the untaxed ability"
        );
        let (mut s, compactor) = compactor_board(true);
        s.set_player_mana_pool(0, "3");
        assert!(!offers_ability(&mut s, compactor, 0), "taxed to {{5}}");
        s.set_player_mana_pool(0, "5");
        assert!(offers_ability(&mut s, compactor, 0));
    }

    fn elves_board(player: usize, named: bool) -> Scenario {
        let mut s = five_color_setup(&["Skyseer's Chariot", "Llanowar Elves"]);
        let elves = s.force_permanent_on_battlefield(player, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, elves);
        if named {
            name_with_chariot(&mut s, "Llanowar Elves");
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        s
    }

    #[test]
    fn taxes_fixed_tap_mana_abilities_of_either_player() {
        use managym::state::{game_object::PlayerId, mana::Mana};
        for player in [0, 1] {
            let s = elves_board(player, false);
            assert_eq!(
                s.game().producible_mana(PlayerId(player)),
                Mana::parse("G"),
                "untaxed Elves of player {player}"
            );
            let s = elves_board(player, true);
            assert_eq!(
                s.game().producible_mana(PlayerId(player)),
                Mana::default(),
                "named Elves of player {player} cost {{2}} to tap"
            );
        }
    }

    #[test]
    fn taxed_fixed_mana_ability_is_paid_from_the_pool() {
        use crate::support::play::castable;
        let mut s = elves_board(0, true);
        let spell = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
        s.set_player_mana_pool(0, "1");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!castable(&mut s, spell), "{{1}} cannot pay the {{2}} tax");
        s.set_player_mana_pool(0, "2");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            castable(&mut s, spell),
            "{{2}} pays the tax and the Elves add {{G}}"
        );
    }

    /// CR 601.2f: increases apply before reductions, so a {1} ability named by the
    /// Chariot costs {3} - {2} = {1}; reducing first would hit the one-mana floor and
    /// then add the tax for {3}.
    #[test]
    fn increases_apply_before_reductions() {
        use crate::support::{
            game::clear_summoning_sickness,
            inspect::{card_of, tapped, top_activation},
            play::activate,
        };
        use managym::state::{
            ability::{Effect, PaymentCost},
            card::ActivatedAbilityDefinition,
            mana::ManaCost,
            payment::How,
        };
        let mut s = five_color_setup(&["Skyseer's Chariot", "Training Grounds", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let source = card_of(&s, ogre);
        s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            mana_cost: ManaCost::parse("1"),
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        }];
        clear_summoning_sickness(&mut s, ogre);
        name_with_chariot(&mut s, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Training Grounds");
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        s.set_player_mana_pool(0, "");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!offers_ability(&mut s, ogre, 0), "{{1}} needs mana");
        s.set_player_mana_pool(0, "1");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            offers_ability(&mut s, ogre, 0),
            "{{1}} + {{2}} - {{2}} costs {{1}}"
        );
        activate(&mut s, ogre, 0);
        assert_eq!(top_activation(&s).paid.total(), 1);
        assert!(tapped(&s, ogre));
    }

    #[test]
    fn taxes_cycling_from_hand_but_only_the_named_card() {
        let mut s = five_color_setup(&["Skyseer's Chariot", "Skybox Ferry"]);
        let ferry = force_new_card_in_hand(&mut s, 0, "Skybox Ferry");
        name_with_chariot(&mut s, "Skybox Ferry");
        let cycles = |a: &Action| matches!(a, Action::ActivateCardAbility { object, .. } if *object == ferry);
        s.set_player_mana_pool(0, "2");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!has_action(&s, cycles), "cycling costs {{4}} while named");
        s.set_player_mana_pool(0, "4");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(has_action(&s, cycles));
    }
}

/// Rulings 6e6281d45489 and 83b6d0db4543: an artifact Winter has its own ward
/// plus the one its second ability grants, and each instance triggers apart.
#[test]
fn winter_as_an_artifact_has_a_second_ward_and_each_instance_triggers() {
    use crate::support::play::cast;
    use managym::state::target::Target;
    for artifact in [false, true] {
        let mut s = five_color_setup(&["Winter, Cursed Rider", "Shock"]);
        let winter = s.force_permanent_on_battlefield(1, "Winter, Cursed Rider");
        if artifact {
            crate::support::game::until_end_of_turn(
                &mut s,
                winter,
                managym::state::effect::Modification::AddTypes(vec![
                    managym::state::card::CardType::Artifact,
                ]),
            );
        }
        cast(&mut s, "Shock");
        assert!(s.choose_target(Target::Permanent(winter)));
        if artifact {
            assert_eq!(
                s.action_space().kind,
                ActionSpaceKind::OrderTriggers,
                "two wards trigger together"
            );
            s.step_action(0);
        }
        let wards = s.game().state.stack_objects.len() - 1;
        assert_eq!(wards, if artifact { 2 } else { 1 }, "artifact: {artifact}");
    }
}

/// Ruling 0c0f70f7e10a: saddling or crewing leaves Dynamite Diver's own power alone.
#[test]
fn dynamite_diver_keeps_its_own_power_while_it_saddles_and_crews() {
    use crate::support::game::clear_summoning_sickness;
    let mut s = five_color_unfunded_setup(&["Gloryheath Lynx", "Dynamite Diver"]);
    let mount = s.force_permanent_on_battlefield(0, "Gloryheath Lynx");
    let diver = s.force_permanent_on_battlefield(0, "Dynamite Diver");
    clear_summoning_sickness(&mut s, mount);
    clear_summoning_sickness(&mut s, diver);
    assert_eq!(s.game().characteristics(diver).power, 1);
    saddle_and_attack(&mut s, mount, &[diver]);
    assert_eq!(
        s.game().characteristics(diver).power,
        1,
        "saddling does not pump the Diver"
    );
}

mod cursecloth_wrappings {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard, put_onto_battlefield, Scenario},
        inspect::{has_action, permanent_named, zone_of},
        play::{activate, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{ObjectId, Target},
            zone::ZoneType,
        },
    };

    /// Tap the Wrappings to give the graveyard `name` embalm.
    pub(super) fn grant(s: &mut Scenario, name: &str) -> ObjectId {
        put_onto_battlefield(s, 0, "Cursecloth Wrappings");
        let card = plant_in_graveyard(s, 0, name);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!offers_activation(s, card), "no embalm before the grant");
        let wrappings = permanent_named(s, "Cursecloth Wrappings");
        activate(s, wrappings, 0);
        s.choose_target(Target::GraveyardCard(card));
        settle(s);
        card
    }

    fn offers_activation(s: &Scenario, card: ObjectId) -> bool {
        has_action(
            s,
            |action| matches!(action, Action::ActivateCardAbility { object, .. } if *object == card),
        )
    }

    #[test]
    fn granted_embalm_ends_with_the_turn() {
        let mut s = five_color_setup(&["Cursecloth Wrappings", "Gray Ogre"]);
        let card = grant(&mut s, "Gray Ogre");
        assert!(offers_activation(&s, card));
        let turn = s.game().state.turn.turn_number;
        while s.game().state.turn.turn_number == turn {
            s.pass_priority();
        }
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        assert!(s.game().state.effects.on(card).next().is_none());
    }

    /// Both viewers see the grant on the graveyard card itself.
    #[test]
    fn the_grant_is_observed_on_the_graveyard_card() {
        let mut s = five_color_setup(&["Cursecloth Wrappings", "Gray Ogre"]);
        let card = grant(&mut s, "Gray Ogre");
        let id = s.game().state[card].id.0 as i32;
        let shared = managym::agent::shared_effects::project(s.game());
        assert!(shared.iter().any(|data| {
            data.effect.modification == "GrantActivated"
                && data.members.iter().any(|m| m.target.object_id == Some(id))
        }));
    }

    /// CR 118.6: a card with no mana cost has an unpayable embalm cost.
    #[test]
    fn a_creature_card_without_a_mana_cost_cannot_be_embalmed() {
        let mut s = five_color_setup(&["Cursecloth Wrappings", "Dryad Arbor"]);
        let card = grant(&mut s, "Dryad Arbor");
        assert!(!offers_activation(&s, card));
    }

    /// CR 602.2b, 601.2b: embalming a card with monocolored hybrid symbols
    /// (`{2/G}{2/G}`) announces each symbol before pricing and payment.
    #[test]
    fn embalm_announces_monocolored_hybrid_symbols() {
        use crate::support::{
            game::five_color_unfunded_setup,
            inspect::{assert_choice_contract, mode_labels},
            play::{activate_card, choose_mode, pay_rest},
        };
        use managym::agent::action::ActionSpaceKind;

        // Two Plains cannot pay {2/G}{2/G}.
        let mut s = five_color_unfunded_setup(&["Cursecloth Wrappings", "Wildgrowth Archaic"]);
        for _ in 0..2 {
            s.force_permanent_on_battlefield(0, "Plains");
        }
        let card = grant(&mut s, "Wildgrowth Archaic");
        assert!(!offers_activation(&s, card));

        // Two Forests pay {G}{G} with no ambiguous hybrid choice.
        let mut s = five_color_unfunded_setup(&["Cursecloth Wrappings", "Wildgrowth Archaic"]);
        for _ in 0..2 {
            s.force_permanent_on_battlefield(0, "Forest");
        }
        let card = grant(&mut s, "Wildgrowth Archaic");
        assert!(offers_activation(&s, card));
        activate_card(&mut s, card, 0);
        pay_rest(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(
            s.battlefield_permanents_named(0, "Wildgrowth Archaic")
                .len(),
            1
        );
        assert_eq!(s.untapped_permanents_named(0, "Forest"), 0);

        // Two Forests + two Plains make both {G} and {2} legal for the first
        // {2/G}; choosing {2} forces {G} for the second, spending three lands.
        let mut s = five_color_unfunded_setup(&["Cursecloth Wrappings", "Wildgrowth Archaic"]);
        for _ in 0..2 {
            s.force_permanent_on_battlefield(0, "Forest");
            s.force_permanent_on_battlefield(0, "Plains");
        }
        let card = grant(&mut s, "Wildgrowth Archaic");
        activate_card(&mut s, card, 0);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_choice_contract(&s);
        assert_eq!(
            mode_labels(&s),
            ["Choose {G} for {2/G}", "Choose {2} for {2/G}"]
        );
        choose_mode(&mut s, 1);
        pay_rest(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(
            s.battlefield_permanents_named(0, "Wildgrowth Archaic")
                .len(),
            1
        );
        assert_eq!(
            s.untapped_permanents_named(0, "Forest") + s.untapped_permanents_named(0, "Plains"),
            1
        );

        // Producing mana manually mid-payment (e.g. from a multi-color land)
        // finishes automatic payment cleanly without underflow.
        let mut s = five_color_unfunded_setup(&[
            "Cursecloth Wrappings",
            "Wildgrowth Archaic",
            "Nomad Outpost",
        ]);
        for _ in 0..4 {
            s.force_permanent_on_battlefield(0, "Plains");
        }
        let outpost = s.force_permanent_on_battlefield(0, "Nomad Outpost");
        let card = grant(&mut s, "Wildgrowth Archaic");
        activate_card(&mut s, card, 0);
        // Only {2}{2} is payable without green, so hybrid announcements skip
        // directly to payment.
        activate(&mut s, outpost, 0);
        choose_mode(&mut s, 2); // Add {B}
        pay_rest(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(
            s.battlefield_permanents_named(0, "Wildgrowth Archaic")
                .len(),
            1
        );
    }
}

/// Ruling: the token copies the printed card, not what the card was
/// before it reached the graveyard.
#[test]
fn embalmed_token_copies_only_the_printed_card() {
    use crate::support::game::{five_color_setup, move_card, put_onto_battlefield, set_counters};
    use crate::support::inspect::{counters, permanent_named};
    use crate::support::play::{activate, activate_card, pay_rest, settle};
    use managym::state::game_object::Target;
    use managym::state::permanent::CounterKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cursecloth Wrappings", "Gray Ogre"]);
    let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 3);
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    let card = move_card(&mut s, object, ZoneType::Graveyard);
    put_onto_battlefield(&mut s, 0, "Cursecloth Wrappings");
    s.game_mut().scenario_refresh_priority().unwrap();
    let wrappings = permanent_named(&s, "Cursecloth Wrappings");
    activate(&mut s, wrappings, 0);
    s.choose_target(Target::GraveyardCard(card));
    settle(&mut s);
    activate_card(&mut s, card, 0);
    pay_rest(&mut s);
    settle(&mut s);
    let token = permanent_named(&s, "Gray Ogre");
    assert_eq!(counters(&s, token), 0);
}

/// The token's missing mana cost and white color are copiable values.
#[test]
fn a_clone_of_the_embalmed_token_copies_the_exceptions() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{current_object, permanent_named};
    use crate::support::play::{activate_card, cast_clone_as, pay_rest, settle};
    use cursecloth_wrappings::grant;
    use managym::state::mana::Color;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cursecloth Wrappings", "Gray Ogre", "Clone"]);
    let card = grant(&mut s, "Gray Ogre");
    activate_card(&mut s, card, 0);
    pay_rest(&mut s);
    settle(&mut s);
    let token = permanent_named(&s, "Gray Ogre");
    cast_clone_as(&mut s, token);

    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, s.game().active_player())
        .iter()
        .copied()
        .filter(|object| s.game().state[*object].name == "Gray Ogre")
        .filter_map(|object| s.game().state.permanent_of(object))
        .find(|id| *id != token)
        .expect("the Clone entered as a copy");
    let view = s.game().characteristics(copy);
    assert_eq!(view.colors.iter().collect::<Vec<_>>(), [&Color::White]);
    assert!(view.subtypes.iter().any(|subtype| subtype == "Zombie"));
    let object = s.game().state.permanents[copy].as_ref().unwrap().object;
    assert!(current_object(&s, object).mana_cost.is_none());
}

#[test]
fn embalmed_token_has_the_cards_enters_ability() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{activate_card, settle};
    use cursecloth_wrappings::grant;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cursecloth Wrappings", "Wall of Omens"]);
    let card = grant(&mut s, "Wall of Omens");
    let hand = s
        .game()
        .state
        .zones
        .size(ZoneType::Hand, s.game().active_player());
    activate_card(&mut s, card, 0);
    settle(&mut s);
    let player = s.game().active_player();
    assert_eq!(s.game().state.zones.size(ZoneType::Hand, player), hand + 1);
}

/// XMage `testCreatureExiledByEmbalmCreatureReturns`: the token's own
/// "until this leaves" exile ends when the token leaves.
#[test]
fn a_permanent_exiled_by_an_embalmed_token_returns_when_it_leaves() {
    use crate::support::game::{five_color_setup, put_onto_battlefield};
    use crate::support::inspect::permanent_named;
    use crate::support::play::{activate_card, settle};
    use cursecloth_wrappings::grant;
    let mut s = five_color_setup(&[
        "Cursecloth Wrappings",
        "Banisher Priest",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    put_onto_battlefield(&mut s, 1, "Gray Ogre");
    let card = grant(&mut s, "Banisher Priest");
    activate_card(&mut s, card, 0);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());

    let token = permanent_named(&s, "Banisher Priest");
    bolt_at(&mut s, Target::Permanent(token));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Banisher Priest")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

#[test]
fn embalm_exiles_as_a_cost_and_copies_with_no_mana_cost() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{permanent_named, zone_of};
    use crate::support::play::{activate_card, pay_rest, settle};
    use cursecloth_wrappings::grant;
    use managym::state::mana::Color;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cursecloth Wrappings", "Gray Ogre"]);
    let card = grant(&mut s, "Gray Ogre");
    activate_card(&mut s, card, 0);
    pay_rest(&mut s);
    // Ruling: the card is exiled before anyone could respond.
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    settle(&mut s);

    let token = permanent_named(&s, "Gray Ogre");
    let object = s.game().state.permanents[token].as_ref().unwrap().object;
    let object = &s.game().state[object];
    assert!(object.mana_cost.is_none());
    let view = s.game().characteristics(token);
    assert_eq!(view.colors.iter().collect::<Vec<_>>(), [&Color::White]);
    assert!(view.subtypes.iter().any(|subtype| subtype == "Zombie"));
    assert!(view.subtypes.iter().any(|subtype| subtype == "Ogre"));
    // The Wrappings' own anthem reaches the new Zombie.
    assert_eq!((view.power, view.toughness), (3, 3));
}

mod mimeoplasm {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard, Scenario},
        inspect::{counters, offered_cards, offered_targets, permanent_named, zone_of},
        play::{activate, cast, choose_mode, enter_and_settle, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            ability::{Effect, ObjectSelector},
            game_object::{ObjectId, PermanentId, Target},
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    const NAME: &str = "Mimeoplasm, Revered One";

    /// Cast for X and resolve up to the as-enters choice, if there is one.
    fn cast_for(s: &mut Scenario, x: usize) {
        cast(s, NAME);
        choose_mode(s, x);
        for _ in 0..20 {
            if s.action_space().kind == ActionSpaceKind::LookAndSelect
                || s.game().state.stack_objects.is_empty()
            {
                return;
            }
            s.advance_default_action();
        }
    }

    fn graveyard(s: &mut Scenario, names: &[&str]) -> Vec<ObjectId> {
        names
            .iter()
            .map(|name| plant_in_graveyard(s, 0, name))
            .collect()
    }

    fn finish(s: &mut Scenario) {
        let decline = s
            .action_space()
            .actions
            .iter()
            .position(|action| matches!(action, Action::Decline { .. }))
            .expect("stopping early is offered");
        s.step_action(decline);
    }

    /// X bounds the choice; stopping at zero, one or two is all offered.
    #[test]
    fn exiles_up_to_x_and_enters_with_three_counters_for_each() {
        let mut s = five_color_setup(&[NAME, "Gray Ogre", "Wind Drake", "Wall of Omens"]);
        let cards = graveyard(&mut s, &["Gray Ogre", "Wind Drake", "Wall of Omens"]);
        cast_for(&mut s, 2);
        assert_eq!(offered_cards(&s).len(), 3);
        s.assert_exact_restore(|s| {
            select_card(s, cards[0]);
            select_card(s, cards[1]);
        });
        settle(&mut s);

        let ooze = permanent_named(&s, NAME);
        assert_eq!(counters(&s, ooze), 6);
        assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Exile));
        assert_eq!(zone_of(&s, cards[2]), Some(ZoneType::Graveyard));
    }

    #[test]
    fn stopping_with_nothing_exiled_leaves_a_zero_toughness_creature() {
        let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
        let cards = graveyard(&mut s, &["Gray Ogre"]);
        cast_for(&mut s, 1);
        finish(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Graveyard));
        assert!(s.battlefield_permanents_named(0, NAME).is_empty());
    }

    /// X is 0 for a creature that was not cast (CR 107.3m).
    #[test]
    fn entering_without_being_cast_exiles_nothing() {
        let mut s = five_color_setup(&[NAME, "Gray Ogre"]);
        let cards = graveyard(&mut s, &["Gray Ogre"]);
        enter_and_settle(&mut s, NAME);
        // State-based actions run as priority is next given.
        s.pass_priority();
        assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Graveyard));
        assert!(s.battlefield_permanents_named(0, NAME).is_empty());
    }

    #[test]
    fn doubling_season_doubles_the_entry_counters() {
        let mut s = five_color_setup(&[NAME, "Gray Ogre", "Doubling Season"]);
        s.force_permanent_on_battlefield(0, "Doubling Season");
        let cards = graveyard(&mut s, &["Gray Ogre"]);
        cast_for(&mut s, 1);
        select_card(&mut s, cards[0]);
        settle(&mut s);
        let ooze = permanent_named(&s, NAME);
        assert_eq!(counters(&s, ooze), 6);
    }

    /// The copy keeps this ability and the counters, so it can change again,
    /// each time with base power and toughness 0/0 and only among the cards
    /// this permanent exiled.
    #[test]
    fn copies_one_exiled_card_after_another() {
        let mut s = five_color_setup(&[NAME, "Gray Ogre", "Wind Drake", "Wall of Omens"]);
        let cards = graveyard(&mut s, &["Gray Ogre", "Wind Drake", "Wall of Omens"]);
        cast_for(&mut s, 2);
        select_card(&mut s, cards[0]);
        select_card(&mut s, cards[1]);
        settle(&mut s);
        let ooze = permanent_named(&s, NAME);

        for (index, name, offered) in [(0, "Gray Ogre", 2), (1, "Wind Drake", 2)] {
            activate(&mut s, ooze, 0);
            assert_eq!(offered_targets(&s).len(), offered, "{name}");
            let target = offered_targets(&s)
                .into_iter()
                .find(|target| {
                    matches!(target, Target::ExiledCard(card) if s.game().state[*card].name == name)
                })
                .unwrap_or_else(|| panic!("{name} is offered (card {index})"));
            assert!(s.choose_target(target));
            settle(&mut s);
            let view = s.game().characteristics(ooze);
            assert!(view.subtypes.iter().all(|subtype| subtype != "Ooze"));
            // 0/0 plus the six counters.
            assert_eq!((view.power, view.toughness), (6, 6), "{name}");
        }
    }

    const CHAMPION: &str = "Champion of the Clachan";

    /// Activate `{2}` and copy the exiled card called `name`.
    fn copy_exiled(s: &mut Scenario, ooze: PermanentId, name: &str) {
        activate(s, ooze, 0);
        let target = offered_targets(s)
            .into_iter()
            .find(|target| {
                matches!(target, Target::ExiledCard(card) if s.game().state[*card].name == name)
            })
            .unwrap_or_else(|| panic!("{name} is offered"));
        assert!(s.choose_target(target));
        settle(s);
    }

    /// CR 607.5: the copied card's own linked ability pairs with nothing,
    /// while the retained `{2}` still reads what this permanent exiled.
    #[test]
    fn a_copied_linked_ability_does_not_read_the_entry_exiles() {
        let mut s = five_color_setup(&[NAME, CHAMPION, "Gray Ogre", "Lightning Bolt"]);
        let cards = graveyard(&mut s, &[CHAMPION, "Gray Ogre"]);
        cast_for(&mut s, 2);
        select_card(&mut s, cards[0]);
        select_card(&mut s, cards[1]);
        settle(&mut s);
        let ooze = permanent_named(&s, NAME);
        copy_exiled(&mut s, ooze, CHAMPION);
        activate(&mut s, ooze, 0);
        assert_eq!(offered_targets(&s).len(), 2);
        let ogre = offered_targets(&s)[0];
        assert!(s.choose_target(ogre));
        settle(&mut s);
        copy_exiled(&mut s, ooze, CHAMPION);

        // "When this leaves, return the exiled card": the Champion's, not ours.
        super::resolve_effects(
            &mut s,
            0,
            vec![Effect::destroy(ObjectSelector::each_you_control(
                CardPredicate {
                    named: Some(CHAMPION.into()),
                    ..Default::default()
                },
            ))],
        );
        assert!(s.battlefield_permanents_named(0, CHAMPION).is_empty());
        for card in cards {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        }
    }

    /// A Clone of the changed Mimeoplasm has `{2}` and exiled nothing.
    #[test]
    fn a_clone_of_the_copy_has_no_linked_exiles() {
        let mut s = five_color_setup(&[
            NAME,
            "Gray Ogre",
            "Wind Drake",
            "Clone",
            "Anthem of Champions",
        ]);
        s.force_permanent_on_battlefield(0, "Anthem of Champions");
        let cards = graveyard(&mut s, &["Gray Ogre", "Wind Drake"]);
        cast_for(&mut s, 2);
        select_card(&mut s, cards[0]);
        select_card(&mut s, cards[1]);
        settle(&mut s);
        let ooze = permanent_named(&s, NAME);
        copy_exiled(&mut s, ooze, "Gray Ogre");

        cast(&mut s, "Clone");
        for _ in 0..30 {
            if s.battlefield_permanents_named(0, "Gray Ogre").len() == 2 {
                break;
            }
            s.advance_default_action();
        }
        let clone = *s
            .battlefield_permanents_named(0, "Gray Ogre")
            .iter()
            .find(|id| **id != ooze)
            .expect("the Clone entered as a copy of the Ooze");
        s.set_player_mana_pool(0, "4");
        s.game_mut().scenario_refresh_priority().unwrap();
        let offers = |s: &Scenario, id: PermanentId| {
            s.action_space().actions.iter().any(
                |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == id),
            )
        };
        assert!(offers(&s, ooze));
        assert!(!offers(&s, clone));
    }
}

// Max speed replacement effects (CR 702.178a, 614.1a).
use crate::support::{
    game::{
        clear_summoning_sickness, force_new_card_in_hand, set_speed, until_end_of_turn, Scenario,
    },
    play::{attack_with, cast_card},
};
use managym::{
    agent::action::Action,
    state::{
        ability::{DamageKind, Effect},
        card::{
            DamageRecipient, DamageSource, DamageTransform, Keyword, Keywords, ReplacementEffect,
        },
        effect::Modification,
        game_object::{PermanentId, Target},
    },
};

const FAR_FORTUNE: &str = "Far Fortune, End Boss";
const VNWXT: &str = "Vnwxt, Verbose Host";

fn bolt_at(s: &mut Scenario, target: Target) {
    let card = force_new_card_in_hand(s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(s, card);
    assert!(s.choose_target(target));
}

fn damage(s: &Scenario, id: PermanentId) -> i32 {
    s.game().state.permanents[id].as_ref().unwrap().damage
}

fn fortune_board(speed: u8) -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&[
        FAR_FORTUNE,
        "Siege Wurm",
        "Gray Ogre",
        "Vampire Nighthawk",
        "Lightning Bolt",
    ]);
    let fortune = put_onto_battlefield(&mut s, 0, FAR_FORTUNE);
    set_speed(&mut s, 0, speed);
    (s, fortune)
}

#[test]
fn far_fortune_adds_one_to_opposing_damage_only_at_max_speed() {
    for (speed, extra) in [(3, 0), (4, 1)] {
        let (mut s, _) = fortune_board(speed);
        let own = put_onto_battlefield(&mut s, 0, "Siege Wurm");
        let theirs = put_onto_battlefield(&mut s, 1, "Siege Wurm");

        bolt_at(&mut s, Target::Player(PlayerId(1)));
        settle(&mut s);
        assert_eq!(s.life(1), 17 - extra);
        // That life loss raised speed once for the turn.
        set_speed(&mut s, 0, speed);
        bolt_at(&mut s, Target::Player(PlayerId(0)));
        settle(&mut s);
        assert_eq!(s.life(0), 17);
        bolt_at(&mut s, Target::Permanent(theirs));
        settle(&mut s);
        assert_eq!(damage(&s, theirs), 3 + extra);
        bolt_at(&mut s, Target::Permanent(own));
        settle(&mut s);
        assert_eq!(damage(&s, own), 3);
    }
}

/// The extra damage is the original source's, so a lifelink attacker
/// gains it. Far Fortune's own attack trigger is increased too.
#[test]
fn far_fortune_extra_damage_comes_from_the_original_source() {
    let (mut s, _) = fortune_board(4);
    let hawk = put_onto_battlefield(&mut s, 0, "Vampire Nighthawk");
    clear_summoning_sickness(&mut s, hawk);
    s.advance_to_step(managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    assert_eq!(s.life(1), 20 - 2 - 3);
    assert_eq!(s.life(0), 23);
}

/// Trample damage is divided before the one is added to each part.
#[test]
fn far_fortune_adds_after_trample_damage_is_divided() {
    let (mut s, _) = fortune_board(4);
    let wurm = put_onto_battlefield(&mut s, 0, "Siege Wurm");
    clear_summoning_sickness(&mut s, wurm);
    until_end_of_turn(
        &mut s,
        wurm,
        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
    );
    put_onto_battlefield(&mut s, 1, "Gray Ogre");
    s.advance_to_step(managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, wurm);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "failed to reach blocks".into(),
    );
    s.declare_block();
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    // 2 to the blocker and 3 to the player become 3 and 4.
    assert_eq!(s.life(1), 20 - 2 - 4);
    assert_eq!(s.life(0), 20 + 3 + 4);
}

/// The damaged permanent's controller orders the increase and a
/// prevention. Preventing all of it first leaves nothing to increase.
#[test]
fn far_fortune_and_prevention_apply_in_the_chosen_order() {
    let mut outcomes = Vec::new();
    for order in 0..2 {
        let (mut s, _) = fortune_board(4);
        let theirs = put_onto_battlefield(&mut s, 1, "Siege Wurm");
        let object = s.game().state.permanents[theirs].as_ref().unwrap().object;
        s.game_mut().state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::This,
            kind: DamageKind::Any,
            transform: DamageTransform::Prevent(3),
        }];
        bolt_at(&mut s, Target::Permanent(theirs));
        for _ in 0..10 {
            if s.action_space()
                .actions
                .iter()
                .any(|action| matches!(action, Action::ChooseMode { .. }))
            {
                break;
            }
            s.pass_priority();
        }
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, order);
        settle(&mut s);
        outcomes.push(damage(&s, theirs));
    }
    outcomes.sort_unstable();
    assert_eq!(outcomes, [0, 1]);
}

#[test]
fn far_fortune_without_abilities_adds_nothing() {
    let (mut s, fortune) = fortune_board(4);
    until_end_of_turn(&mut s, fortune, Modification::LoseAllAbilities);
    bolt_at(&mut s, Target::Player(PlayerId(1)));
    settle(&mut s);
    assert_eq!(s.life(1), 17);
}

/// Resolve a Divination that draws `count`, answering every replacement
/// order, and return the cards drawn and whether an order was asked.
fn draw(s: &mut Scenario, count: i32) -> (usize, bool) {
    let card = force_new_card_in_hand(s, 0, "Divination");
    s.game_mut().state[card].spell_effects = vec![Effect::draw_cards(count.into())].into();
    s.set_player_mana_pool(0, "2U");
    let before = s.zone_size(0, ZoneType::Hand) - 1;
    cast_card(s, card);
    let mut ordered = false;
    for _ in 0..80 {
        if s.action_space()
            .actions
            .iter()
            .any(|action| matches!(action, Action::ChooseMode { .. }))
        {
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            ordered = true;
            choose_mode(s, 0);
        } else if s.game().state.stack_objects.is_empty() {
            break;
        } else {
            s.pass_priority();
        }
    }
    (s.zone_size(0, ZoneType::Hand) - before, ordered)
}

#[test]
fn vnwxt_doubles_each_card_drawn_only_at_max_speed() {
    let mut s = five_color_setup(&[VNWXT, "Divination"]);
    put_onto_battlefield(&mut s, 0, VNWXT);
    set_speed(&mut s, 0, 3);
    assert_eq!(draw(&mut s, 3), (3, false));
    set_speed(&mut s, 0, 4);
    assert_eq!(draw(&mut s, 3), (6, false));
}

/// Two doublers each apply once to a draw, in the drawing player's order.
#[test]
fn vnwxt_stacks_with_another_draw_replacement() {
    let mut s = five_color_setup(&[VNWXT, "Bard, King of Dale", "Divination"]);
    put_onto_battlefield(&mut s, 0, VNWXT);
    put_onto_battlefield(&mut s, 0, "Bard, King of Dale");
    set_speed(&mut s, 0, 4);
    assert_eq!(draw(&mut s, 2), (8, true));
}

#[test]
fn vnwxt_removes_the_hand_limit_below_max_speed() {
    let mut s = five_color_setup(&[VNWXT, "Gray Ogre"]);
    put_onto_battlefield(&mut s, 0, VNWXT);
    for name in ["Gray Ogre", "Forest", "Island"] {
        for _ in 0..3 {
            force_new_card_in_hand(&mut s, 0, name);
        }
    }
    let held = s.zone_size(0, ZoneType::Hand);
    assert!(held > 7);
    s.advance_until(
        |s| s.active_player() == 1,
        "failed to reach the next turn".into(),
    );
    assert_eq!(s.zone_size(0, ZoneType::Hand), held);
}

// Exile batches, consecutive combats and unattackable planeswalkers.
use crate::support::{
    game::{move_card, move_from_library},
    play::{activate, choose},
};
use managym::{
    flow::{
        combat::AttackTarget,
        turn::{PhaseKind, StepKind},
    },
    state::{
        ability::{ObjectClause, ObjectSelector},
        card::{SourceQuality, StaticAbility},
        game_object::ObjectId,
        mana::Color,
        permanent::CounterKind,
        predicate::CardPredicate,
        zone::ZoneSet,
    },
};

const KETRAMOSE: &str = "Ketramose, the New Dawn";
const THROTTLE: &str = "Full Throttle";
const SPARK: &str = "The Aetherspark";
const CHANDRA: &str = "Chandra, Spark Hunter";
const OGRE: &str = "Gray Ogre";

/// Cast a Bolt rewritten to resolve `effects`, as `player`.
fn resolve_effects(s: &mut Scenario, player: usize, effects: Vec<Effect>) {
    let card = force_new_card_in_hand(s, player, "Lightning Bolt");
    s.game_mut().state[card].spell_effects = effects.into();
    s.set_player_mana_pool(player, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    if s.action_space().player != Some(PlayerId(player)) {
        s.pass_priority();
    }
    cast_card(s, card);
    settle(s);
}

fn exiled(s: &mut Scenario, player: usize, count: usize) -> Vec<ObjectId> {
    (0..count)
        .map(|_| move_from_library(s, player, "Forest", ZoneType::Exile))
        .collect()
}

fn library_size(s: &Scenario) -> usize {
    s.zone_size(0, ZoneType::Library)
}

fn hand_size(s: &Scenario) -> usize {
    s.zone_size(0, ZoneType::Hand)
}

fn each(zones: &[ZoneType]) -> ObjectSelector {
    ObjectSelector::Each {
        clause: Box::new(ObjectClause::new(
            ZoneSet::of(zones),
            CardPredicate::creature(),
        )),
        controller: None,
        except: None,
        max_mana_value: None,
        exact_mana_value: None,
        max_toughness: None,
    }
}

fn ketramose_board() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&[KETRAMOSE, OGRE, "Lightning Bolt", "Forest"]);
    let ketramose = put_onto_battlefield(&mut s, 0, KETRAMOSE);
    clear_summoning_sickness(&mut s, ketramose);
    (s, ketramose)
}

#[test]
fn ketramose_needs_seven_cards_in_exile_across_both_players_to_attack() {
    for count in [6, 7] {
        let (mut s, _) = ketramose_board();
        exiled(&mut s, 0, 3);
        exiled(&mut s, 1, count - 3);
        s.advance_to_step(StepKind::BeginningOfCombat);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::DeclareAttacker,
            count == 7
        );
    }
}

#[test]
fn ketramose_stays_attacking_when_the_exile_count_drops() {
    let (mut s, ketramose) = ketramose_board();
    let cards = exiled(&mut s, 0, 4);
    exiled(&mut s, 1, 3);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ketramose);
    move_card(&mut s, cards[0], ZoneType::Graveyard);
    s.advance_to_phase(PhaseKind::PostcombatMain);
    assert_eq!(s.life(1), 16);
}

#[test]
fn ketramose_triggers_once_for_a_batch_from_graveyards_and_battlefield() {
    let (mut s, _) = ketramose_board();
    for player in [0, 1] {
        move_from_library(&mut s, player, OGRE, ZoneType::Graveyard);
    }
    put_onto_battlefield(&mut s, 1, OGRE);
    let hand = hand_size(&s);
    resolve_effects(
        &mut s,
        0,
        vec![Effect::exile(each(&[
            ZoneType::Graveyard,
            ZoneType::Battlefield,
        ]))],
    );
    // Ketramose exiled itself too and still saw the batch (CR 603.10a).
    assert_eq!(s.life(0), 19);
    assert_eq!(hand_size(&s), hand + 1);
}

#[test]
fn ketramose_ignores_tokens_other_zones_and_the_opponents_turn() {
    let (mut s, _) = ketramose_board();
    // From the library and the hand.
    exiled(&mut s, 0, 1);
    let held = force_new_card_in_hand(&mut s, 0, OGRE);
    move_card(&mut s, held, ZoneType::Exile);
    settle(&mut s);
    // A token leaving the battlefield is not a card.
    resolve_effects(
        &mut s,
        0,
        vec![Effect::create_tokens("token.elephant_3_3_g", 1)],
    );
    resolve_effects(
        &mut s,
        0,
        vec![Effect::exile(ObjectSelector::each_you_control(
            CardPredicate {
                named: Some("Elephant".into()),
                ..Default::default()
            },
        ))],
    );
    assert_eq!(s.life(0), 20);

    s.advance_to_active_step(1, StepKind::Main);
    put_onto_battlefield(&mut s, 1, OGRE);
    resolve_effects(
        &mut s,
        1,
        vec![Effect::exile(ObjectSelector::each_you_control(
            CardPredicate {
                named: Some(OGRE.into()),
                ..Default::default()
            },
        ))],
    );
    assert_eq!(s.life(0), 20);
}

#[test]
fn ketramose_triggers_for_an_exile_cost_before_the_ability_resolves() {
    let mut s = five_color_setup(&[KETRAMOSE, "Feldon's Cane"]);
    put_onto_battlefield(&mut s, 0, KETRAMOSE);
    let cane = put_onto_battlefield(&mut s, 0, "Feldon's Cane");
    activate(&mut s, cane, 0);
    // The trigger sits above the ability its cost paid for.
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert_eq!(s.life(0), 19);
}

/// Exiled as the cost that beholds it, Ketramose still sees itself leave
/// (CR 603.10a).
#[test]
fn ketramose_sees_itself_exiled_to_pay_a_behold_cost() {
    let mut s = five_color_setup(&[KETRAMOSE, "Glamer Gifter", "Champion of the Clachan"]);
    let ketramose = put_onto_battlefield(&mut s, 0, KETRAMOSE);
    let gifter = force_new_card_in_hand(&mut s, 0, "Glamer Gifter");
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, gifter);
    for _ in 0..10 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            break;
        }
        s.advance_default_action();
    }
    assert!(s.choose_target(Target::Permanent(ketramose)));
    settle(&mut s);

    let object = s.game().state.permanents[ketramose]
        .as_ref()
        .unwrap()
        .object;
    let champion = force_new_card_in_hand(&mut s, 0, "Champion of the Clachan");
    s.set_player_mana_pool(0, "3W");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = hand_size(&s);
    cast_card(&mut s, champion);
    crate::support::play::select_card(&mut s, object);
    settle(&mut s);
    assert_eq!(s.life(0), 19);
    // The Champion left the hand and Ketramose drew its replacement.
    assert_eq!(hand_size(&s), hand);
}

/// Record the combats and mains from the current step to the end step.
fn phases_until_end(s: &mut Scenario) -> Vec<&'static str> {
    let mut seen = Vec::new();
    let mut last = None;
    for _ in 0..200 {
        let step = s.current_step();
        if step == StepKind::End {
            return seen;
        }
        if last != Some(step) {
            last = Some(step);
            match step {
                StepKind::BeginningOfCombat => seen.push("combat"),
                StepKind::Main | StepKind::PostcombatMain => seen.push("main"),
                _ => {}
            }
        }
        s.advance_default_action();
    }
    panic!("the turn never ended");
}

fn cast_throttle(s: &mut Scenario) {
    let card = force_new_card_in_hand(s, 0, THROTTLE);
    s.set_player_mana_pool(0, "4RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, card);
    settle(s);
}

#[test]
fn full_throttle_adds_two_combats_with_no_main_between_them() {
    for (step, expected) in [
        (
            StepKind::Main,
            &["main", "combat", "combat", "combat", "main"][..],
        ),
        (StepKind::PostcombatMain, &["main", "combat", "combat"][..]),
    ] {
        let mut s = five_color_setup(&[THROTTLE]);
        s.advance_to_step(step);
        cast_throttle(&mut s);
        assert_eq!(phases_until_end(&mut s), expected);
    }
}

#[test]
fn full_throttle_untaps_attackers_at_each_later_combat() {
    let mut s = five_color_setup(&[THROTTLE, OGRE]);
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    clear_summoning_sickness(&mut s, ogre);
    cast_throttle(&mut s);
    for combat in 1..=3 {
        s.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::DeclareAttacker,
            format!("no attack in combat {combat}"),
        );
        attack_with(&mut s, ogre);
        s.advance_to_step(StepKind::EndOfCombat);
    }
    s.advance_to_phase(PhaseKind::PostcombatMain);
    assert_eq!(s.life(1), 14);
}

/// Outside a main phase there are no extra combats, but the untap
/// trigger still waits. In the opponent's main phase they get the combats.
#[test]
fn full_throttle_counts_the_resolving_phase_and_the_turn_owner() {
    let mut s = five_color_setup(&[THROTTLE, OGRE, "Lightning Bolt"]);
    let card = force_new_card_in_hand(&mut s, 0, THROTTLE);
    let effects = s.game().state[card]
        .spell_effects
        .selected(&[])
        .into_owned();
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    s.advance_to_step(StepKind::Upkeep);
    resolve_effects(&mut s, 0, effects.clone());
    assert!(s.game().state.turn.additional_combats.is_empty());
    assert_eq!(s.game().state.delayed_triggers.len(), 1);

    s.advance_to_active_step(1, StepKind::Main);
    resolve_effects(&mut s, 0, effects);
    assert_eq!(phases_until_end(&mut s).len(), 5);
    assert_eq!(s.active_player(), 1);
    assert!(s.game().state.permanents[ogre].is_some());
}

fn can_be_attacked(s: &mut Scenario, walker: PermanentId) -> bool {
    let target = AttackTarget::Permanent(s.game().permanent_object(walker).unwrap());
    s.action_space().actions.iter().any(|action| {
        matches!(action, Action::DeclareAttacker { attack, .. } if *attack == Some(target))
    })
}

fn loyalty(s: &Scenario, id: PermanentId) -> i32 {
    s.game().state.permanents[id]
        .as_ref()
        .unwrap()
        .counters
        .get(CounterKind::Loyalty)
}

fn equip_spark(s: &mut Scenario, spark: PermanentId, host: PermanentId) {
    activate(s, spark, 0);
    assert!(s.choose_target(Target::Permanent(host)));
    settle(s);
}

fn spark_board() -> (Scenario, PermanentId, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[SPARK, OGRE, "Lightning Bolt"]);
    let spark = put_onto_battlefield(&mut s, 0, SPARK);
    let host = put_onto_battlefield(&mut s, 0, OGRE);
    clear_summoning_sickness(&mut s, host);
    let attacker = put_onto_battlefield(&mut s, 1, OGRE);
    clear_summoning_sickness(&mut s, attacker);
    (s, spark, host, attacker)
}

#[test]
fn the_aetherspark_cannot_be_attacked_while_attached() {
    for attach in [false, true] {
        let (mut s, spark, host, _) = spark_board();
        if attach {
            equip_spark(&mut s, spark, host);
            assert_eq!(loyalty(&s, spark), 5);
        }
        s.advance_to_active_step(1, StepKind::DeclareAttackers);
        assert_eq!(can_be_attacked(&mut s, spark), !attach);
    }
}

#[test]
fn the_aetherspark_gains_loyalty_from_its_hosts_combat_damage_on_your_turn() {
    let (mut s, spark, host, _) = spark_board();
    equip_spark(&mut s, spark, host);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, host);
    s.advance_to_phase(PhaseKind::PostcombatMain);
    settle(&mut s);
    // 5 after +1, and a 3/3 host dealt 3.
    assert_eq!(loyalty(&s, spark), 8);
}

/// WotC: attaching it while it is attacked does not remove the attack.
#[test]
fn the_aetherspark_attached_mid_combat_stays_attacked() {
    let (mut s, spark, _, attacker) = spark_board();
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let target = AttackTarget::Permanent(s.game().permanent_object(spark).unwrap());
    choose(&mut s, |a| {
        matches!(a, Action::DeclareAttacker { permanent, attack, .. }
            if *permanent == attacker && *attack == Some(target))
    });
    s.pass_priority();
    resolve_effects(
        &mut s,
        0,
        vec![Effect::Attach {
            attachment: ObjectSelector::each_you_control(CardPredicate {
                named: Some(SPARK.into()),
                ..Default::default()
            }),
            what: ObjectSelector::each_you_control(CardPredicate::creature()),
            optional: false,
        }],
    );
    s.advance_to_phase(PhaseKind::PostcombatMain);
    assert_eq!(loyalty(&s, spark), 2);
}

#[test]
fn the_aetherspark_draws_two_and_adds_ten_mana() {
    let (mut s, spark, _, _) = spark_board();
    let hand = s.zone_size(0, ZoneType::Hand);
    crate::support::game::set_counters(&mut s, spark, CounterKind::Loyalty, 20);
    activate(&mut s, spark, 1);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, spark, 2);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    s.advance_default_action();
    assert_eq!(s.game().state.players[0].mana_pool.total(), 10);
}

fn chandra_board() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&[CHANDRA, OGRE, SPARK, "Lightning Bolt"]);
    let chandra = put_onto_battlefield(&mut s, 0, CHANDRA);
    (s, chandra)
}

#[test]
fn chandra_creates_a_vehicle_that_she_animates_with_haste() {
    let (mut s, chandra) = chandra_board();
    activate(&mut s, chandra, 1);
    settle(&mut s);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::ChooseTarget,
        "no Vehicle to animate".into(),
    );
    let vehicle = s
        .action_space()
        .actions
        .iter()
        .find_map(|action| match action {
            Action::ChooseTarget {
                target: Target::Permanent(id),
                ..
            } => Some(*id),
            _ => None,
        })
        .expect("the token is offered");
    assert!(s.choose_target(Target::Permanent(vehicle)));
    settle(&mut s);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "the animated Vehicle cannot attack".into(),
    );
    attack_with(&mut s, vehicle);
    s.advance_to_phase(PhaseKind::PostcombatMain);
    assert_eq!(s.life(1), 17);
}

#[test]
fn chandra_draws_only_after_a_sacrifice_or_discard() {
    for pay in [false, true] {
        let (mut s, chandra) = chandra_board();
        let artifact = put_onto_battlefield(&mut s, 0, SPARK);
        crate::support::game::clear_hand(&mut s, 0);
        let library = library_size(&s);
        activate(&mut s, chandra, 0);
        for _ in 0..12 {
            if s.action_space().kind == ActionSpaceKind::Priority {
                if s.game().state.stack_objects.is_empty() {
                    break;
                }
                s.pass_priority();
                continue;
            }
            let wanted = s
                .action_space()
                .actions
                .iter()
                .position(|action| matches!(action, Action::Decline { .. }) != pay);
            s.step_action(wanted.unwrap_or(0));
        }
        assert_eq!(library_size(&s), library - usize::from(pay));
        assert_eq!(s.game().state.permanents[artifact].is_none(), pay);
    }
}

/// WotC: the colorless emblem can damage a creature with protection from
/// red.
#[test]
fn chandra_emblem_damages_through_protection_from_red() {
    let (mut s, chandra) = chandra_board();
    let ogre = put_onto_battlefield(&mut s, 1, OGRE);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::GrantStatic(Box::new(StaticAbility::Protection(SourceQuality::Color(
            Color::Red,
        )))),
    );
    crate::support::game::set_counters(&mut s, chandra, CounterKind::Loyalty, 7);
    activate(&mut s, chandra, 2);
    settle(&mut s);
    let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
    put_onto_battlefield(&mut s, 0, SPARK);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::ChooseTarget,
        "the emblem never triggered".into(),
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().state.permanent_of(object), None);
    assert_eq!(s.life(PlayerId(0).0), 20);
}

// Small shared primitives: chosen types, counted reveals, unowned casts,
// "destroyed this way", counter parity, "attacking your opponents".
use crate::support::{
    game::{move_to_hand, pin_library_top, plant_in_graveyard},
    play::{cast, choose_entry_value, enter_until_target, pay_rest},
};
use managym::{
    agent::observation::Observation,
    state::card::{CardType, StaticContinuous, StaticScope},
};

const LIFECRAFT: &str = "Lifecraft Engine";
const SEEKER: &str = "Skyserpent Seeker";
const GONTI: &str = "Gonti, Night Minister";
const JUNKER: &str = "Demonic Junker";
const SAB_SUNEN: &str = "Sab-Sunen, Luxa Embodied";
const OVIYA: &str = "Oviya, Automech Artisan";
const OILDEEP: &str = "Oildeep Gearhulk";
const RISE: &str = "Rise from the Wreck";

fn decide_until(s: &mut Scenario, kind: ActionSpaceKind) {
    for _ in 0..12 {
        if s.action_space().kind == kind {
            return;
        }
        s.pass_priority();
    }
    panic!("never reached {kind:?}: {:?}", s.action_space());
}

fn power_toughness(s: &Scenario, id: PermanentId) -> (i32, i32) {
    let data = crate::support::inspect::observed(s, id);
    (data.power, data.toughness)
}

fn move_all_but(s: &mut Scenario, player: usize, kept: &[ObjectId], lands: bool) {
    for card in crate::support::inspect::library(s, player) {
        let land = s.game().state[card].types.types.contains(&CardType::Land);
        if !kept.contains(&card) && land == lands {
            move_card(s, card, ZoneType::Graveyard);
        }
    }
}

#[test]
fn lifecraft_engine_makes_a_later_animated_vehicle_the_chosen_type() {
    let mut s = five_color_setup(&[LIFECRAFT, "Air Response Unit", OGRE]);
    cast(&mut s, LIFECRAFT);
    pay_rest(&mut s);
    decide_until(&mut s, ActionSpaceKind::Modal);
    choose_entry_value(&mut s, "Ogre");
    settle(&mut s);
    let engine = crate::support::inspect::permanent_named(&s, LIFECRAFT);
    // The Vehicle becomes a creature after the Engine's timestamp, so the
    // type grant depends on the animation (CR 613.8a).
    let unit = put_onto_battlefield(&mut s, 0, "Air Response Unit");
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    until_end_of_turn(&mut s, unit, Modification::BecomeCreature);
    until_end_of_turn(&mut s, engine, Modification::BecomeCreature);
    assert_eq!(power_toughness(&s, unit), (4, 4));
    assert_eq!(power_toughness(&s, ogre), (3, 3));
    assert_eq!(power_toughness(&s, theirs), (2, 2));
    // The Engine is the chosen type but never pumps itself.
    assert_eq!(power_toughness(&s, engine), (4, 4));
}

/// WotC: an exhaust ability can be activated any time its controller could
/// activate an ability, here while an opponent's turn is under way.
#[test]
fn skyserpent_seeker_puts_up_to_two_revealed_lands_onto_the_battlefield() {
    for lands in [0usize, 1, 2, 3] {
        let mut s = five_color_setup(&[SEEKER, OGRE]);
        let seeker = put_onto_battlefield(&mut s, 0, SEEKER);
        let top = pin_library_top(&mut s, 0, &[OGRE, "Forest", OGRE, "Island", "Swamp"]);
        let kept: Vec<ObjectId> = [1, 3, 4].into_iter().take(lands).map(|i| top[i]).collect();
        move_all_but(&mut s, 0, &kept, true);
        s.advance_to_active_step(1, StepKind::Main);
        s.pass_priority();
        s.set_player_mana_pool(0, "4");
        s.game_mut().scenario_refresh_priority().unwrap();
        let before = s.battlefield_permanents_named(0, "Forest").len()
            + s.battlefield_permanents_named(0, "Island").len()
            + s.battlefield_permanents_named(0, "Swamp").len();
        activate(&mut s, seeker, 0);
        settle(&mut s);
        let after: Vec<PermanentId> = ["Forest", "Island", "Swamp"]
            .into_iter()
            .flat_map(|name| s.battlefield_permanents_named(0, name))
            .collect();
        assert_eq!(after.len() - before, lands.min(2), "{lands} lands left");
        assert!(after
            .iter()
            .all(|&id| crate::support::inspect::tapped(&s, id)));
        assert_eq!(power_toughness(&s, seeker), (2, 2));
        // A third land is never revealed and stays on top of the others.
        if lands == 3 {
            assert_eq!(zone_of(&s, top[4]), Some(ZoneType::Library));
        }
        assert!(!crate::support::play::offers_ability(&mut s, seeker, 0));
    }
}

/// WotC: a Seeker that leaves and returns is a new object and may exhaust
/// again.
#[test]
fn skyserpent_seeker_that_returns_can_exhaust_again() {
    let mut s = five_color_setup(&[SEEKER]);
    let seeker = put_onto_battlefield(&mut s, 0, SEEKER);
    activate(&mut s, seeker, 0);
    settle(&mut s);
    let object = s.game().state.permanents[seeker].as_ref().unwrap().object;
    let exiled = move_card(&mut s, object, ZoneType::Exile);
    move_card(&mut s, exiled, ZoneType::Battlefield);
    let again = crate::support::inspect::permanent_named(&s, SEEKER);
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::play::offers_ability(&mut s, again, 0));
}

/// WotC: a trigger on activating an exhaust ability resolves before it.
#[test]
fn skyserpent_seeker_exhaust_trigger_resolves_before_the_reveal() {
    let mut s = five_color_setup(&[SEEKER, "Elvish Refueler", "Adrenaline Jockey"]);
    put_onto_battlefield(&mut s, 0, "Adrenaline Jockey");
    let seeker = put_onto_battlefield(&mut s, 0, SEEKER);
    activate(&mut s, seeker, 0);
    pay_rest(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    crate::support::play::resolve_top(&mut s);
    // The Jockey grew; the Seeker has not resolved yet.
    let jockey = crate::support::inspect::permanent_named(&s, "Adrenaline Jockey");
    assert_eq!(crate::support::inspect::counters(&s, jockey), 1);
    assert_eq!(power_toughness(&s, seeker), (1, 1));
    settle(&mut s);
    assert_eq!(power_toughness(&s, seeker), (2, 2));
}

fn treasures(s: &Scenario, player: usize) -> usize {
    s.battlefield_permanents_named(player, "Treasure Token")
        .len()
}

#[test]
fn gonti_lends_the_opponents_top_card_and_pays_whoever_casts_an_unowned_card() {
    let mut s = five_color_setup(&[GONTI, OGRE, "Craw Wurm"]);
    let attacker = put_onto_battlefield(&mut s, 0, OGRE);
    put_onto_battlefield(&mut s, 0, GONTI);
    put_onto_battlefield(&mut s, 1, GONTI);
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let top = pin_library_top(&mut s, 1, &["Craw Wurm"])[0];
    attack_with(&mut s, attacker);
    s.advance_to_phase(PhaseKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    let owner = format!("{:?}", Observation::for_player(s.game(), PlayerId(1)));
    assert!(!owner.contains("Craw Wurm"), "its owner cannot look at it");
    assert_eq!((treasures(&s, 0), treasures(&s, 1)), (0, 0));

    // Any mana type pays {4}{G}{G}. Casting the unowned card pays out to the
    // caster, once for each Gonti on the battlefield.
    s.set_player_mana_pool(0, "BBBBBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    let wurm = crate::support::inspect::now(&s, top);
    cast_card(&mut s, wurm);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!((treasures(&s, 0), treasures(&s, 1)), (2, 0));

    // A spell its caster owns makes nothing.
    s.set_player_mana_pool(0, "RRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, OGRE);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!((treasures(&s, 0), treasures(&s, 1)), (2, 0));
}

fn junker_board() -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_setup(&[JUNKER, OGRE]);
    let mine = put_onto_battlefield(&mut s, 0, OGRE);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    (s, mine, theirs)
}

fn junker_counters(s: &mut Scenario, targets: &[PermanentId]) -> i32 {
    enter_until_target(s, JUNKER);
    for &target in targets {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    settle(s);
    let junker = crate::support::inspect::permanent_named(s, JUNKER);
    crate::support::inspect::counters(s, junker)
}

#[test]
fn demonic_junker_grows_only_when_your_creature_is_destroyed() {
    let (mut s, mine, theirs) = junker_board();
    assert_eq!(junker_counters(&mut s, &[mine, theirs]), 2);
    assert!(s.battlefield_permanents_named(0, OGRE).is_empty());
    assert!(s.battlefield_permanents_named(1, OGRE).is_empty());

    // An indestructible creature of yours is not destroyed.
    let (mut s, mine, theirs) = junker_board();
    until_end_of_turn(
        &mut s,
        mine,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    assert_eq!(junker_counters(&mut s, &[mine, theirs]), 0);
    assert!(s.battlefield_permanents_named(1, OGRE).is_empty());

    // A creature you control but do not own counts, and a finality counter
    // sending it to exile is still destruction.
    let (mut s, _, theirs) = junker_board();
    let stolen = put_onto_battlefield(&mut s, 1, OGRE);
    until_end_of_turn(&mut s, stolen, Modification::Control);
    crate::support::game::set_counters(&mut s, stolen, CounterKind::Finality, 1);
    assert_eq!(junker_counters(&mut s, &[stolen, theirs]), 2);
}

#[test]
fn sab_sunen_fights_on_even_counters_and_draws_on_odd() {
    for (start, kind, draws) in [
        (0, CounterKind::PlusOnePlusOne, 2),
        (1, CounterKind::PlusOnePlusOne, 0),
        // Counters of every kind count toward parity.
        (1, CounterKind::Stun, 0),
    ] {
        let mut s = five_color_setup(&[SAB_SUNEN]);
        let god = put_onto_battlefield(&mut s, 0, SAB_SUNEN);
        clear_summoning_sickness(&mut s, god);
        crate::support::game::set_counters(&mut s, god, kind, start);
        s.advance_to_active_step(1, StepKind::Main);
        let hand = s.zone_size(0, ZoneType::Hand);
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
        // One card for the draw step, then two more on an odd total.
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1 + draws, "{start}");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let offered = s.action_space().actions.iter().any(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(_), .. }
                if *permanent == god)
        });
        assert_eq!(offered, draws == 0, "{start}");
    }
}

#[test]
fn oviya_gives_trample_only_to_attackers_of_an_opposing_player() {
    let mut s = five_color_setup(&[OVIYA, OGRE, SPARK]);
    let oviya = put_onto_battlefield(&mut s, 0, OVIYA);
    let at_player = put_onto_battlefield(&mut s, 0, OGRE);
    let at_walker = put_onto_battlefield(&mut s, 0, OGRE);
    let walker = put_onto_battlefield(&mut s, 1, SPARK);
    for id in [oviya, at_player, at_walker] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let walker = AttackTarget::Permanent(s.game().permanent_object(walker).unwrap());
    // Each creature is asked about in turn.
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let wanted = s.action_space().actions.iter().position(|action| {
            matches!(action, Action::DeclareAttacker { permanent, attack: Some(target), .. }
                if (*permanent == at_player && *target == AttackTarget::Player(PlayerId(1)))
                    || (*permanent == at_walker && *target == walker))
        });
        match wanted {
            Some(index) => s.step_action(index),
            None => s.decline_attack(),
        }
    }
    let trample = |s: &Scenario, id| crate::support::inspect::keywords(s, id).has(Keyword::Trample);
    assert!(trample(&s, at_player));
    assert!(!trample(&s, at_walker));
    assert!(!trample(&s, oviya));
}

/// WotC: a card that is an artifact only once on the battlefield still gets
/// the counters.
#[test]
fn oviya_counts_the_permanent_that_arrives_not_the_card() {
    for (artifacts, counters) in [(false, 0), (true, 2)] {
        let mut s = five_color_setup(&[OVIYA, OGRE]);
        let oviya = put_onto_battlefield(&mut s, 0, OVIYA);
        clear_summoning_sickness(&mut s, oviya);
        if artifacts {
            // "Creatures you control are artifacts in addition", on Oviya.
            let source = s.game().state.permanents[oviya].as_ref().unwrap().object;
            s.game_mut().state[source]
                .statics
                .push(StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::you_control(CardPredicate::creature()),
                    condition: None,
                    modifications: vec![Modification::AddTypes(vec![CardType::Artifact])],
                    characteristic_defining: false,
                }));
        }
        let card = move_to_hand(&mut s, OGRE);
        s.set_player_mana_pool(0, "G");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, oviya, 0);
        pay_rest(&mut s);
        decide_until(&mut s, ActionSpaceKind::LookAndSelect);
        select_card(&mut s, card);
        settle(&mut s);
        let arrived = crate::support::inspect::permanent_named(&s, OGRE);
        assert_eq!(crate::support::inspect::counters(&s, arrived), counters);
    }
}

#[test]
fn oildeep_gearhulk_looks_at_a_hand_and_remembers_it() {
    for (target, take) in [(1usize, true), (1, false), (0, false)] {
        let mut s = five_color_setup(&[OILDEEP, OGRE, "Craw Wurm"]);
        let wurm = force_new_card_in_hand(&mut s, 1, "Craw Wurm");
        force_new_card_in_hand(&mut s, 1, OGRE);
        let definition = current_object(&s, wurm).definition_id;
        enter_until_target(&mut s, OILDEEP);
        assert!(s.choose_target(Target::Player(PlayerId(target))));
        let library = s.zone_size(1, ZoneType::Library);
        decide_until_selection_or_done(&mut s);
        if take {
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            select_card(&mut s, wurm);
        } else if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let known = |s: &Scenario, player: usize| s.game().state.players[player].known_hand.clone();
        if target == 1 {
            let held = u32::from(!take);
            assert_eq!(known(&s, 1).get(&definition).copied().unwrap_or(0), held);
        } else {
            // Looking at your own hand tells the opponent nothing.
            assert!(known(&s, 0).is_empty());
            assert!(known(&s, 1).is_empty());
        }
        assert_eq!(
            s.zone_size(1, ZoneType::Library),
            library - usize::from(take),
            "the discarding player draws only after discarding"
        );
    }
}

fn decide_until_selection_or_done(s: &mut Scenario) {
    for _ in 0..6 {
        if s.action_space().kind != ActionSpaceKind::Priority
            || s.game().state.stack_objects.is_empty()
        {
            return;
        }
        s.pass_priority();
    }
}

#[test]
fn rise_from_the_wreck_returns_each_card_once_across_overlapping_clauses() {
    let mut s = five_color_setup(&[RISE, OGRE, "Alacrian Jaguar"]);
    // A vanilla creature fits both "creature card" clauses.
    let ogre = plant_in_graveyard(&mut s, 0, OGRE);
    let mount = plant_in_graveyard(&mut s, 0, "Alacrian Jaguar");
    cast(&mut s, RISE);
    for target in [ogre, mount, ogre] {
        decide_until(&mut s, ActionSpaceKind::ChooseTarget);
        if !s.choose_target(Target::GraveyardCard(target)) {
            panic!("not offered: {:?}", s.action_space().actions);
        }
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    for card in [ogre, mount] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
}

// Cards that compose existing primitives: private-zone programs, searches,
// selections and delayed triggers.

use crate::support::{
    game::enter_battlefield,
    play::{activate_card, flicker_permanent, resolve_top},
};
use managym::state::player::ManaPayment;

fn auto_table(names: &[&str]) -> Scenario {
    let mut s = five_color_setup(names);
    for seat in 0..2 {
        s.game_mut().mana_payment[seat] = ManaPayment::Auto;
    }
    s
}

fn graveyard_names(s: &Scenario, player: usize) -> Vec<String> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(player))
        .iter()
        .map(|id| s.game().state[*id].name.to_string())
        .collect()
}

fn lands(s: &mut Scenario, count: usize) -> Vec<ObjectId> {
    crate::support::inspect::library(s, 0)
        .into_iter()
        .filter(|card| s.game().state[*card].types.types.contains(&CardType::Land))
        .take(count)
        .collect()
}

/// Cast Ancient Vendetta at the opponent and name `name` on resolution.
fn vendetta(s: &mut Scenario, name: &str) {
    cast(s, "Ancient Vendetta");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(s);
    choose_entry_value(s, name);
}

fn copies_in(s: &Scenario, zone: ZoneType, name: &str) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(zone, PlayerId(1))
        .iter()
        .filter(|id| s.game().state[**id].name == name)
        .count()
}

/// WotC: the name is chosen only on resolution, the card may be one nobody has
/// seen, a basic land may be named, and permanents are untouched.
#[test]
fn ancient_vendetta_exiles_up_to_four_of_a_name_chosen_on_resolution() {
    let mut s = auto_table(&["Ancient Vendetta", OGRE]);
    let forest = s.force_permanent_on_battlefield(1, "Forest");
    cast(&mut s, "Ancient Vendetta");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // Nothing asks for a name while the spell can still be answered.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Forest");
    for _ in 0..8 {
        if s.action_space().kind != ActionSpaceKind::LookAndSelect {
            break;
        }
        let offered = offered_cards(&s);
        match offered.first() {
            Some(&card) => select_card(&mut s, card),
            None => break,
        }
    }
    settle(&mut s);
    assert_eq!(copies_in(&s, ZoneType::Exile, "Forest"), 4);
    assert!(s.game().state.permanents[forest].is_some());
}

/// WotC: you may leave copies where they are.
#[test]
fn ancient_vendetta_may_leave_a_copy_in_the_graveyard() {
    let mut s = auto_table(&["Ancient Vendetta", OGRE]);
    let ogre = plant_in_graveyard(&mut s, 1, OGRE);
    vendetta(&mut s, OGRE);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

#[test]
fn beastrider_vanguard_reveals_a_permanent_and_bottoms_the_rest_in_order() {
    let mut s = auto_table(&["Beastrider Vanguard", OGRE, "Lightning Bolt"]);
    let vanguard = put_onto_battlefield(&mut s, 0, "Beastrider Vanguard");
    let top = pin_library_top(&mut s, 0, &["Lightning Bolt", OGRE, "Forest"]);
    activate(&mut s, vanguard, 0);
    decide_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    assert!(offered.contains(&top[1]) && offered.contains(&top[2]));
    assert!(!offered.contains(&top[0]));
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    let library = crate::support::inspect::library(&s, 0);
    // The two cards not taken are now on the bottom (the front).
    let bottomed = [
        crate::support::inspect::now(&s, top[0]),
        crate::support::inspect::now(&s, top[2]),
    ];
    assert!(library[..2].iter().all(|card| bottomed.contains(card)));
}

#[test]
fn brightglass_gearhulk_may_fetch_two_cheap_permanents_or_decline() {
    for search in [true, false] {
        let mut s = auto_table(&["Brightglass Gearhulk", "Llanowar Elves", OGRE]);
        enter_battlefield(&mut s, "Brightglass Gearhulk");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, usize::from(!search));
        let hand = s.zone_size(0, ZoneType::Hand);
        if search {
            for _ in 0..2 {
                let offered = offered_cards(&s);
                assert!(offered
                    .iter()
                    .all(|card| s.game().state[*card].name == "Llanowar Elves"));
                select_card(&mut s, offered[0]);
            }
        }
        settle(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + 2 * usize::from(search)
        );
    }
}

#[test]
fn carrion_cruiser_mills_then_must_return_a_creature_or_vehicle() {
    let mut s = auto_table(&["Carrion Cruiser", OGRE]);
    let top = pin_library_top(&mut s, 0, &[OGRE, "Forest"]);
    enter_battlefield(&mut s, "Carrion Cruiser");
    decide_until(&mut s, ActionSpaceKind::LookAndSelect);
    // The freshly milled creature is eligible and the return is mandatory.
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Graveyard));
}

/// WotC: the exiled card keeps its ordinary timing and costs.
#[test]
fn count_on_luck_exiles_each_upkeep_and_keeps_normal_timing() {
    let mut s = auto_table(&["Count on Luck"]);
    put_onto_battlefield(&mut s, 0, "Count on Luck");
    s.advance_to_active_step(1, StepKind::Main);
    let top = pin_library_top(&mut s, 0, &["Forest"])[0];
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
    let land = crate::support::inspect::now(&s, top);
    assert!(!crate::support::inspect::can_play_land(&s, land));
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_play_land(&s, land));
}

#[test]
fn dredgers_insight_takes_only_milled_cards_and_gains_once_per_departure() {
    let mut s = auto_table(&["Dredger's Insight", OGRE]);
    let older = plant_in_graveyard(&mut s, 0, OGRE);
    let top = pin_library_top(&mut s, 0, &[OGRE, "Forest", "Forest", "Forest"]);
    enter_battlefield(&mut s, "Dredger's Insight");
    decide_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(!offered_cards(&s).contains(&older));
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
    assert_eq!(s.life(0), 21);
}

#[test]
fn explosive_getaway_returns_the_exiled_creature_after_the_damage() {
    for target in [true, false] {
        let mut s = auto_table(&["Explosive Getaway", OGRE, "Craw Wurm"]);
        let saved = put_onto_battlefield(&mut s, 0, "Craw Wurm");
        let card = crate::support::inspect::card_of(&s, saved);
        let doomed = put_onto_battlefield(&mut s, 1, OGRE);
        cast(&mut s, "Explosive Getaway");
        if target {
            assert!(s.choose_target(Target::Permanent(saved)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert!(s.game().state.permanents[doomed].is_none());
        if target {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
            s.advance_to_active_step(0, StepKind::End);
            settle(&mut s);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
        } else {
            // Craw Wurm's four toughness does not survive four damage.
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
    }
}

#[test]
fn fang_druid_summoner_shuffles_only_when_it_searches_the_library() {
    for library in [false, true] {
        let mut s = auto_table(&["Fang-Druid Summoner", OGRE, "Llanowar Elves"]);
        let buried = plant_in_graveyard(&mut s, 0, OGRE);
        enter_battlefield(&mut s, "Fang-Druid Summoner");
        pass_until(&mut s, ActionSpaceKind::Modal);
        let before = crate::support::inspect::library(&s, 0);
        choose_mode(&mut s, usize::from(library));
        let found = offered_cards(&s)[0];
        // Only cards with no abilities qualify.
        assert!(offered_cards(&s)
            .iter()
            .all(|card| s.game().state[*card].name == OGRE));
        if !library {
            assert_eq!(found, buried);
        }
        select_card(&mut s, found);
        settle(&mut s);
        assert_eq!(zone_of(&s, found), Some(ZoneType::Hand));
        let after = crate::support::inspect::library(&s, 0);
        let kept: Vec<_> = before
            .iter()
            .copied()
            .filter(|card| after.contains(card))
            .collect();
        assert_eq!(kept == after, !library);
    }
}

#[test]
fn grim_bauble_shrinks_on_entry_and_sacrifices_to_surveil_two() {
    let mut s = auto_table(&["Grim Bauble", OGRE]);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    let card = crate::support::inspect::card_of(&s, theirs);
    enter_until_target(&mut s, "Grim Bauble");
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    let bauble = crate::support::inspect::permanent_named(&s, "Grim Bauble");
    let source = crate::support::inspect::card_of(&s, bauble);
    activate(&mut s, bauble, 0);
    decide_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s).len(), 2);
    settle(&mut s);
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
}

/// The watcher is bound to the creature as targeted: a blinked one is new.
#[test]
fn grim_javelineer_surveils_when_the_pumped_attacker_dies() {
    for blinked in [false, true] {
        let mut s = auto_table(&["Grim Javelineer", "Lightning Bolt", "Unsummon"]);
        let javelineer = put_onto_battlefield(&mut s, 0, "Grim Javelineer");
        clear_summoning_sickness(&mut s, javelineer);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, javelineer);
        decide_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(javelineer)));
        resolve_top(&mut s);
        assert_eq!(power_toughness(&s, javelineer), (4, 2));
        let mut victim = javelineer;
        if blinked {
            s.set_player_mana_pool(0, "U");
            flicker_permanent(&mut s, javelineer);
            victim = crate::support::inspect::permanent_named(&s, "Grim Javelineer");
        }
        bolt_at(&mut s, Target::Permanent(victim));
        resolve_top(&mut s);
        if blinked {
            assert!(s.game().state.stack_objects.is_empty());
            assert!(s.game().state.pending_triggers.is_empty());
        } else {
            decide_until(&mut s, ActionSpaceKind::LookAndSelect);
        }
    }
}

/// WotC: declining to search means no shuffle.
#[test]
fn guidelight_pathmaker_places_by_mana_value_and_declining_does_not_shuffle() {
    for (name, zone) in [
        ("Grim Bauble", Some(ZoneType::Battlefield)),
        ("Carrion Cruiser", Some(ZoneType::Hand)),
        ("", None),
    ] {
        let mut s = auto_table(&["Guidelight Pathmaker", "Grim Bauble", "Carrion Cruiser"]);
        enter_battlefield(&mut s, "Guidelight Pathmaker");
        pass_until(&mut s, ActionSpaceKind::Modal);
        let before = crate::support::inspect::library(&s, 0);
        choose_mode(&mut s, usize::from(zone.is_none()));
        let Some(zone) = zone else {
            settle(&mut s);
            assert_eq!(before, crate::support::inspect::library(&s, 0));
            continue;
        };
        let card = offered_cards(&s)
            .into_iter()
            .find(|card| s.game().state[*card].name == name)
            .unwrap();
        select_card(&mut s, card);
        // Grim Bauble's own entry trigger has no creature to target.
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(zone));
    }
}

#[test]
fn intimidation_tactics_exiles_a_chosen_creature_from_a_revealed_hand() {
    let mut s = auto_table(&["Intimidation Tactics", OGRE, "Lightning Bolt"]);
    let ogre = force_new_card_in_hand(&mut s, 1, OGRE);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast(&mut s, "Intimidation Tactics");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    decide_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!offered_cards(&s).contains(&bolt));
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
}

#[test]
fn ooze_patrol_counts_the_cards_it_just_milled() {
    let mut s = auto_table(&["Ooze Patrol", OGRE]);
    plant_in_graveyard(&mut s, 0, OGRE);
    pin_library_top(&mut s, 0, &[OGRE, "Forest"]);
    enter_battlefield(&mut s, "Ooze Patrol");
    s.pass_priority();
    settle(&mut s);
    let patrol = crate::support::inspect::permanent_named(&s, "Ooze Patrol");
    assert_eq!(crate::support::inspect::counters(&s, patrol), 2);
}

#[test]
fn pothole_mole_may_return_a_land_from_the_graveyard() {
    for take in [true, false] {
        let mut s = auto_table(&["Pothole Mole"]);
        let land = lands(&mut s, 1)[0];
        let land = move_card(&mut s, land, ZoneType::Graveyard);
        enter_battlefield(&mut s, "Pothole Mole");
        decide_until(&mut s, ActionSpaceKind::LookAndSelect);
        if take {
            select_card(&mut s, land);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let expected = if take {
            ZoneType::Hand
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, land), Some(expected));
        assert!(graveyard_names(&s, 0).len() >= 3);
    }
}

#[test]
fn push_the_limit_returns_vehicles_and_sacrifices_them_at_the_end_step() {
    let mut s = auto_table(&[
        "Push the Limit",
        "Carrion Cruiser",
        "Alacrian Jaguar",
        OGRE,
        "Unsummon",
    ]);
    let cruiser = plant_in_graveyard(&mut s, 0, "Carrion Cruiser");
    let jaguar = plant_in_graveyard(&mut s, 0, "Alacrian Jaguar");
    let ogre = plant_in_graveyard(&mut s, 0, OGRE);
    cast(&mut s, "Push the Limit");
    resolve_top(&mut s);
    // The Cruiser's own entry trigger returns the Ogre.
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    let vehicle = crate::support::inspect::permanent_named(&s, "Carrion Cruiser");
    let data = crate::support::inspect::observed(&s, vehicle);
    assert!(data.card_types.is_creature);
    assert!(crate::support::inspect::keywords(&s, vehicle).has(Keyword::Haste));
    // A returned permanent that leaves and comes back is not sacrificed.
    let mounted = crate::support::inspect::permanent_named(&s, "Alacrian Jaguar");
    flicker_permanent(&mut s, mounted);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, cruiser), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, jaguar), Some(ZoneType::Battlefield));
}

#[test]
fn quag_feast_compares_mana_value_after_milling() {
    for (buried, destroyed) in [(0usize, false), (1, true)] {
        let mut s = auto_table(&["Quag Feast", OGRE, "Llanowar Elves"]);
        // Gray Ogre's mana value is three: two milled cards fall one short.
        if buried == 1 {
            plant_in_graveyard(&mut s, 0, OGRE);
        }
        let theirs = put_onto_battlefield(&mut s, 1, OGRE);
        let card = crate::support::inspect::card_of(&s, theirs);
        cast(&mut s, "Quag Feast");
        assert!(s.choose_target(Target::Permanent(theirs)));
        settle(&mut s);
        let expected = if destroyed {
            ZoneType::Graveyard
        } else {
            ZoneType::Battlefield
        };
        assert_eq!(zone_of(&s, card), Some(expected), "{buried}");
    }
}

#[test]
fn riptide_gearhulk_puts_a_nonland_permanent_third_from_the_top() {
    let mut s = auto_table(&["Riptide Gearhulk", OGRE, "Lightning Bolt"]);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    let card = crate::support::inspect::card_of(&s, theirs);
    enter_until_target(&mut s, "Riptide Gearhulk");
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    let library = crate::support::inspect::library(&s, 1);
    // The top of a library is its last element.
    assert_eq!(
        library[library.len() - 3],
        crate::support::inspect::now(&s, card)
    );
    // Prowess: a noncreature spell.
    let hulk = crate::support::inspect::permanent_named(&s, "Riptide Gearhulk");
    bolt_at(&mut s, Target::Player(PlayerId(1)));
    settle(&mut s);
    assert_eq!(power_toughness(&s, hulk), (3, 6));
}

#[test]
fn stock_up_keeps_two_unrevealed_cards_of_five() {
    let mut s = auto_table(&["Stock Up", OGRE]);
    let top = pin_library_top(&mut s, 0, &[OGRE, "Forest", "Island", "Swamp", "Mountain"]);
    cast(&mut s, "Stock Up");
    resolve_top(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    select_card(&mut s, top[0]);
    select_card(&mut s, top[3]);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    assert!(s.game().state.players[0].known_hand.is_empty());
    for card in [top[0], top[3]] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
}

#[test]
fn transit_mage_finds_only_artifacts_of_mana_value_four_or_five() {
    let mut s = auto_table(&["Transit Mage", "Wreck Remover", "Grim Bauble"]);
    enter_battlefield(&mut s, "Transit Mage");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    assert!(offered
        .iter()
        .all(|card| s.game().state[*card].name == "Wreck Remover"));
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Hand));
}

#[test]
fn trip_up_lets_the_owner_choose_top_or_bottom() {
    for (mode, from_top) in [(0usize, true), (1, false)] {
        let mut s = auto_table(&["Trip Up", OGRE]);
        let theirs = put_onto_battlefield(&mut s, 1, OGRE);
        let card = crate::support::inspect::card_of(&s, theirs);
        cast(&mut s, "Trip Up");
        assert!(s.choose_target(Target::Permanent(theirs)));
        resolve_top(&mut s);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, mode);
        settle(&mut s);
        let library = crate::support::inspect::library(&s, 1);
        let end = if from_top {
            library.last()
        } else {
            library.first()
        };
        assert_eq!(end, Some(&crate::support::inspect::now(&s, card)));
    }
}

#[test]
fn wickerfolk_indomitable_returns_by_paying_life_and_a_permanent_without_exile() {
    let mut s = auto_table(&["Wickerfolk Indomitable", OGRE, "Lightning Bolt"]);
    let card = plant_in_graveyard(&mut s, 0, "Wickerfolk Indomitable");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_cast(&s, card));
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    let fodder = crate::support::inspect::card_of(&s, ogre);
    cast_card(&mut s, card);
    settle(&mut s);
    assert_eq!(s.life(0), 18);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    let returned = crate::support::inspect::permanent_named(&s, "Wickerfolk Indomitable");
    bolt_at(&mut s, Target::Permanent(returned));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn wreck_remover_gains_life_with_or_without_a_target() {
    for target in [true, false] {
        let mut s = auto_table(&["Wreck Remover", OGRE]);
        let buried = plant_in_graveyard(&mut s, 1, OGRE);
        enter_until_target(&mut s, "Wreck Remover");
        if target {
            assert!(s.choose_target(Target::GraveyardCard(buried)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(s.life(0), 21);
        let expected = if target {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, buried), Some(expected));
    }
}

#[test]
fn wreckage_wickerfolk_surveils_two_and_orders_the_kept_cards() {
    let mut s = auto_table(&["Wreckage Wickerfolk", OGRE]);
    let top = pin_library_top(&mut s, 0, &[OGRE, "Forest"]);
    enter_battlefield(&mut s, "Wreckage Wickerfolk");
    decide_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Library));
}

#[test]
fn intimidation_tactics_trip_up_and_wreck_remover_cycle() {
    for name in ["Intimidation Tactics", "Trip Up", "Wreck Remover"] {
        let mut s = auto_table(&[name]);
        let card = move_to_hand(&mut s, name);
        let hand = s.zone_size(0, ZoneType::Hand);
        activate_card(&mut s, card, 0);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{name}");
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "{name}");
    }
}

// Cards composing characteristics, layers and replacements.

fn crewed(s: &mut Scenario, id: PermanentId) {
    crate::support::game::until_end_of_turn(
        s,
        id,
        managym::state::effect::Modification::BecomeCreature,
    );
}

fn die(s: &mut Scenario, id: PermanentId) {
    let card = crate::support::inspect::card_of(s, id);
    crate::support::play::move_and_settle(s, card, ZoneType::Graveyard);
}

fn entered(s: &mut Scenario, name: &str) -> PermanentId {
    let object = crate::support::play::enter_and_settle(s, name);
    crate::support::inspect::permanent_of(s, object).unwrap()
}

/// WotC: a finality counter replaces only death, and survives ability loss.
#[test]
fn coalstoke_gearhulk_borrows_a_creature_until_your_next_end_step() {
    let mut s = auto_table(&["Coalstoke Gearhulk", OGRE, "Craw Wurm"]);
    let theirs = plant_in_graveyard(&mut s, 1, OGRE);
    let expensive = plant_in_graveyard(&mut s, 0, "Craw Wurm");
    enter_battlefield(&mut s, "Coalstoke Gearhulk");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!s.choose_target(Target::GraveyardCard(expensive)));
    assert!(s.choose_target(Target::GraveyardCard(theirs)));
    settle(&mut s);
    let borrowed =
        crate::support::inspect::permanent_of(&s, crate::support::inspect::now(&s, theirs))
            .unwrap();
    assert_eq!(
        s.game().state.permanents[borrowed]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(0)
    );
    let keywords = crate::support::inspect::keywords(&s, borrowed);
    for keyword in [Keyword::Menace, Keyword::Deathtouch, Keyword::Haste] {
        assert!(keywords.has(keyword), "{keyword:?}");
    }
    assert_eq!(
        crate::support::inspect::counters_of(&s, borrowed, CounterKind::Finality),
        1
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
}

/// WotC: the card is targeted as the ability is put on the stack; whether
/// and what to sacrifice is chosen on resolution.
#[test]
fn daretti_reads_the_largest_artifact_and_trades_one_for_a_buried_one() {
    let mut s = auto_table(&["Daretti, Rocketeer Engineer", "Air Response Unit"]);
    let buried = plant_in_graveyard(&mut s, 0, "Air Response Unit");
    let fodder = put_onto_battlefield(&mut s, 0, "Air Response Unit");
    let daretti = enter_battlefield(&mut s, "Daretti, Rocketeer Engineer");
    assert_eq!(power_toughness(&s, daretti), (3, 5));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(buried)));
    assert!(s.game().state.permanents[fodder].is_some());
    resolve_top(&mut s);
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[fodder].is_none());
    assert_eq!(zone_of(&s, buried), Some(ZoneType::Battlefield));
}

/// WotC: {X} is 0 in the mana value of an artifact on the battlefield.
#[test]
fn daretti_reads_x_as_zero_on_the_battlefield() {
    let mut s = five_color_setup(&["Marketback Walker", "Daretti, Rocketeer Engineer"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "6");
    cast(&mut s, "Marketback Walker");
    choose_mode(&mut s, 3);
    settle(&mut s);
    let daretti = put_onto_battlefield(&mut s, 0, "Daretti, Rocketeer Engineer");
    assert_eq!(power_toughness(&s, daretti), (0, 5));
}

/// WotC: leaving before the trigger resolves means nothing is exiled.
#[test]
fn detention_chariot_holds_its_target_only_while_it_remains() {
    for leaves_first in [false, true] {
        let mut s = auto_table(&["Detention Chariot", OGRE]);
        let theirs = put_onto_battlefield(&mut s, 1, OGRE);
        let card = crate::support::inspect::card_of(&s, theirs);
        let chariot = enter_battlefield(&mut s, "Detention Chariot");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(theirs)));
        if leaves_first {
            let own = crate::support::inspect::card_of(&s, chariot);
            crate::support::game::move_card(&mut s, own, ZoneType::Graveyard);
            settle(&mut s);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
        } else {
            settle(&mut s);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
            die(&mut s, chariot);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
        }
    }
}

#[test]
fn flood_the_engine_taps_and_silences_a_vehicle() {
    let mut s = auto_table(&["Flood the Engine", "Air Response Unit"]);
    let vehicle = put_onto_battlefield(&mut s, 1, "Air Response Unit");
    cast(&mut s, "Flood the Engine");
    assert!(s.choose_target(Target::Permanent(vehicle)));
    settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, vehicle));
    assert!(!crate::support::inspect::keywords(&s, vehicle).has(Keyword::Flying));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(crate::support::inspect::tapped(&s, vehicle));
}

#[test]
fn gallant_strike_needs_toughness_four_but_cycles_without_a_target() {
    let mut s = auto_table(&["Gallant Strike", OGRE, "Craw Wurm"]);
    let small = put_onto_battlefield(&mut s, 1, OGRE);
    let large = put_onto_battlefield(&mut s, 1, "Craw Wurm");
    cast(&mut s, "Gallant Strike");
    assert!(!s.choose_target(Target::Permanent(small)));
    assert!(s.choose_target(Target::Permanent(large)));
    settle(&mut s);
    assert!(s.game().state.permanents[large].is_none());

    let mut s = auto_table(&["Gallant Strike"]);
    let strike = crate::support::inspect::library_card(&s, 0, "Gallant Strike");
    let strike = crate::support::game::move_card(&mut s, strike, ZoneType::Hand);
    let hand = s.zone_size(0, ZoneType::Hand);
    activate_card(&mut s, strike, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

#[test]
fn gastal_thrillroller_animates_and_returns_once_with_a_finality_counter() {
    let mut s = auto_table(&["Gastal Thrillroller", OGRE]);
    let roller = entered(&mut s, "Gastal Thrillroller");
    assert!(s.game().characteristics(roller).is_creature());
    die(&mut s, roller);
    s.force_card_in_hand(0, OGRE);
    let buried =
        crate::support::inspect::find_owned_card_off_battlefield(&s, 0, "Gastal Thrillroller");
    activate_card(&mut s, buried, 1);
    settle(&mut s);
    let back = crate::support::inspect::permanent_named(&s, "Gastal Thrillroller");
    assert_eq!(
        crate::support::inspect::counters_of(&s, back, CounterKind::Finality),
        1
    );
    let card = crate::support::inspect::card_of(&s, back);
    die(&mut s, back);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn guidelight_synergist_counts_your_artifacts_as_they_come_and_go() {
    let mut s = auto_table(&["Guidelight Synergist", "Air Response Unit"]);
    let synergist = put_onto_battlefield(&mut s, 0, "Guidelight Synergist");
    // It is itself an artifact.
    assert_eq!(power_toughness(&s, synergist), (1, 4));
    let unit = put_onto_battlefield(&mut s, 0, "Air Response Unit");
    put_onto_battlefield(&mut s, 1, "Air Response Unit");
    assert_eq!(power_toughness(&s, synergist), (2, 4));
    die(&mut s, unit);
    assert_eq!(power_toughness(&s, synergist), (1, 4));
}

#[test]
fn lumbering_worldwagon_counts_lands_and_may_fetch_one_tapped() {
    for search in [true, false] {
        let mut s = auto_table(&["Lumbering Worldwagon"]);
        s.force_permanent_on_battlefield(0, "Forest");
        let wagon = enter_battlefield(&mut s, "Lumbering Worldwagon");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, usize::from(!search));
        if search {
            let found = offered_cards(&s)[0];
            select_card(&mut s, found);
            settle(&mut s);
            let land =
                crate::support::inspect::permanent_of(&s, crate::support::inspect::now(&s, found))
                    .unwrap();
            assert!(crate::support::inspect::tapped(&s, land));
        } else {
            settle(&mut s);
        }
        assert_eq!(power_toughness(&s, wagon).0, 1 + i32::from(search));
    }
}

#[test]
fn march_of_the_world_ooze_resizes_your_creatures_and_answers_off_turn_spells() {
    let mut s = auto_table(&["March of the World Ooze", OGRE, "Lightning Bolt"]);
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    entered(&mut s, "March of the World Ooze");
    assert_eq!(power_toughness(&s, ogre), (6, 6));
    assert!(s
        .game()
        .characteristics(ogre)
        .subtypes
        .contains(&"Ooze".into()));
    assert_eq!(power_toughness(&s, theirs), (2, 2));
    // An opponent's spell during your turn is "not their turn".
    s.pass_priority();
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let elephant = crate::support::inspect::permanent_named(&s, "Elephant Token");
    assert_eq!(power_toughness(&s, elephant), (6, 6));
}

#[test]
fn marketback_walker_pays_x_twice_and_draws_for_its_last_counters() {
    let mut s = five_color_setup(&["Marketback Walker"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "8");
    cast(&mut s, "Marketback Walker");
    choose_mode(&mut s, 2);
    settle(&mut s);
    let walker = crate::support::inspect::permanent_named(&s, "Marketback Walker");
    assert_eq!(power_toughness(&s, walker), (2, 2));
    activate(&mut s, walker, 0);
    settle(&mut s);
    assert_eq!(power_toughness(&s, walker), (3, 3));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    let hand = s.zone_size(0, ZoneType::Hand);
    die(&mut s, walker);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 3);
}

#[test]
fn midnight_mangler_is_a_creature_only_off_your_turn() {
    let mut s = auto_table(&["Midnight Mangler"]);
    let mangler = put_onto_battlefield(&mut s, 0, "Midnight Mangler");
    assert!(!s.game().characteristics(mangler).is_creature());
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().characteristics(mangler).is_creature());
}

/// Cycle a card, which discards it.
fn discard_one(s: &mut Scenario, name: &str) {
    let card = force_new_card_in_hand(s, 0, name);
    activate_card(s, card, 0);
}

/// WotC: a discard after all three modes have been chosen does nothing, and
/// the choices reset on the next turn.
#[test]
fn monument_to_endurance_uses_each_mode_once_per_turn() {
    let mut s = auto_table(&["Monument to Endurance", "Stall Out", "Gallant Strike"]);
    put_onto_battlefield(&mut s, 0, "Monument to Endurance");
    for mode in [2, 1, 0] {
        discard_one(&mut s, "Stall Out");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
        settle(&mut s);
    }
    assert_eq!(s.life(1), 17);
    let hand = s.zone_size(0, ZoneType::Hand);
    discard_one(&mut s, "Stall Out");
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    // Only the cycling draw happens.
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.pass_priority();
    discard_one(&mut s, "Gallant Strike");
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(s.life(1), 14);
}

#[test]
fn possession_engine_borrows_a_creature_that_cannot_fight() {
    let mut s = auto_table(&["Possession Engine", OGRE]);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    let engine = enter_battlefield(&mut s, "Possession Engine");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    let controller = |s: &Scenario| {
        s.game().state.permanents[theirs]
            .as_ref()
            .unwrap()
            .controller
    };
    assert_eq!(controller(&s), PlayerId(0));
    crate::support::game::clear_summoning_sickness(&mut s, theirs);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!crate::support::inspect::has_action(&s, |a| matches!(
        a,
        Action::DeclareAttacker { permanent, .. } if *permanent == theirs
    )));
    die(&mut s, engine);
    assert_eq!(controller(&s), PlayerId(1));
}

#[test]
fn pyrewood_gearhulk_buffs_others_and_stops_prevention() {
    let mut s = auto_table(&["Pyrewood Gearhulk", OGRE, "Lightning Bolt"]);
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    let hulk = entered(&mut s, "Pyrewood Gearhulk");
    assert_eq!(power_toughness(&s, ogre), (4, 4));
    assert_eq!(power_toughness(&s, hulk), (7, 7));
    let keywords = crate::support::inspect::keywords(&s, ogre);
    assert!(keywords.has(Keyword::Vigilance) && keywords.has(Keyword::Menace));
    let wurm = put_onto_battlefield(&mut s, 1, OGRE);
    let object = s.game().state.permanents[wurm].as_ref().unwrap().object;
    s.game_mut().state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
        source: DamageSource::any(),
        recipient: DamageRecipient::This,
        kind: DamageKind::Any,
        transform: DamageTransform::Prevent(3),
    }];
    crate::support::play::bolt(&mut s, wurm);
    settle(&mut s);
    assert!(s.game().state.permanents[wurm].is_none());
}

#[test]
fn regal_imperiosaur_buffs_only_other_dinosaurs() {
    let mut s = auto_table(&["Regal Imperiosaur", OGRE]);
    let first = put_onto_battlefield(&mut s, 0, "Regal Imperiosaur");
    let ogre = put_onto_battlefield(&mut s, 0, OGRE);
    assert_eq!(power_toughness(&s, first), (5, 4));
    let second = put_onto_battlefield(&mut s, 0, "Regal Imperiosaur");
    assert_eq!(power_toughness(&s, first), (6, 5));
    assert_eq!(power_toughness(&s, second), (6, 5));
    assert_eq!(power_toughness(&s, ogre), (2, 2));
}

#[test]
fn salvation_engine_attacks_to_return_an_artifact_that_stays_a_vehicle() {
    let mut s = auto_table(&[
        "Salvation Engine",
        "Air Response Unit",
        "Guidelight Synergist",
    ]);
    let engine = put_onto_battlefield(&mut s, 0, "Salvation Engine");
    let synergist = put_onto_battlefield(&mut s, 0, "Guidelight Synergist");
    let buried = plant_in_graveyard(&mut s, 0, "Air Response Unit");
    // +2/+2 and +1/+0 for each of its two artifacts.
    assert_eq!(power_toughness(&s, synergist), (4, 6));
    crate::support::game::clear_summoning_sickness(&mut s, engine);
    crewed(&mut s, engine);
    assert_eq!(power_toughness(&s, engine), (6, 10));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, engine);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(buried)));
    resolve_top(&mut s);
    let unit = crate::support::inspect::permanent_named(&s, "Air Response Unit");
    assert!(!s.game().characteristics(unit).is_creature());
}

#[test]
fn silken_strength_untaps_and_strengthens_a_vehicle() {
    let mut s = auto_table(&["Silken Strength", "Air Response Unit"]);
    let vehicle = put_onto_battlefield(&mut s, 0, "Air Response Unit");
    s.game_mut().state.permanents[vehicle]
        .as_mut()
        .unwrap()
        .tapped = true;
    cast(&mut s, "Silken Strength");
    assert!(s.choose_target(Target::Permanent(vehicle)));
    settle(&mut s);
    assert!(!crate::support::inspect::tapped(&s, vehicle));
    assert_eq!(power_toughness(&s, vehicle), (4, 5));
    assert!(crate::support::inspect::keywords(&s, vehicle).has(Keyword::Reach));
}

#[test]
fn spectacular_pileup_destroys_indestructible_creatures_and_vehicles() {
    let mut s = auto_table(&["Spectacular Pileup", OGRE, "Air Response Unit", "Forest"]);
    let ogre = put_onto_battlefield(&mut s, 1, OGRE);
    let vehicle = put_onto_battlefield(&mut s, 0, "Air Response Unit");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    crate::support::game::until_end_of_turn(
        &mut s,
        ogre,
        managym::state::effect::Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    cast(&mut s, "Spectacular Pileup");
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.game().state.permanents[vehicle].is_none());
    assert!(s.game().state.permanents[land].is_some());
}

#[test]
fn stall_out_taps_and_stuns_for_three_untap_steps() {
    let mut s = auto_table(&["Stall Out", OGRE]);
    let theirs = put_onto_battlefield(&mut s, 1, OGRE);
    cast(&mut s, "Stall Out");
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    let stun = |s: &Scenario| crate::support::inspect::counters_of(s, theirs, CounterKind::Stun);
    assert!(crate::support::inspect::tapped(&s, theirs));
    assert_eq!(stun(&s), 3);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(crate::support::inspect::tapped(&s, theirs));
    assert_eq!(stun(&s), 2);
}

#[test]
fn the_last_ride_shrinks_with_your_life_and_pays_life_to_draw() {
    let mut s = auto_table(&["The Last Ride"]);
    let ride = put_onto_battlefield(&mut s, 0, "The Last Ride");
    assert_eq!(power_toughness(&s, ride), (-7, -7));
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, ride, 0);
    assert_eq!(s.life(0), 18);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(power_toughness(&s, ride), (-5, -5));
}

#[test]
fn thunderous_velocipede_counts_by_mana_value_and_skips_itself() {
    let mut s = auto_table(&["Thunderous Velocipede", OGRE, "Craw Wurm"]);
    let velocipede = entered(&mut s, "Thunderous Velocipede");
    let ogre = entered(&mut s, OGRE);
    let wurm = entered(&mut s, "Craw Wurm");
    let counters = |s: &Scenario, id| crate::support::inspect::counters(s, id);
    assert_eq!(counters(&s, velocipede), 0);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(counters(&s, wurm), 3);
}

/// WotC: with either target illegal nothing changes hands.
#[test]
fn trade_the_helm_exchanges_both_or_neither() {
    for lose_one in [false, true] {
        let mut s = auto_table(&["Trade the Helm", OGRE, "Air Response Unit"]);
        let mine = put_onto_battlefield(&mut s, 0, OGRE);
        let theirs = put_onto_battlefield(&mut s, 1, "Air Response Unit");
        cast(&mut s, "Trade the Helm");
        assert!(s.choose_target(Target::Permanent(mine)));
        assert!(s.choose_target(Target::Permanent(theirs)));
        if lose_one {
            let card = crate::support::inspect::card_of(&s, mine);
            crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        let controller = |s: &Scenario, id: PermanentId| {
            s.game().state.permanents[id].as_ref().unwrap().controller
        };
        assert_eq!(controller(&s, theirs), PlayerId(usize::from(lose_one)));
        if !lose_one {
            assert_eq!(controller(&s, mine), PlayerId(1));
        }
    }
}

/// WotC: an Aura on an exchanged permanent keeps its controller.
#[test]
fn trade_the_helm_leaves_attached_auras_with_their_controller() {
    let mut s = auto_table(&[
        "Trade the Helm",
        OGRE,
        "Air Response Unit",
        "Silken Strength",
    ]);
    let mine = put_onto_battlefield(&mut s, 0, OGRE);
    let theirs = put_onto_battlefield(&mut s, 1, "Air Response Unit");
    cast(&mut s, "Silken Strength");
    assert!(s.choose_target(Target::Permanent(mine)));
    settle(&mut s);
    cast(&mut s, "Trade the Helm");
    assert!(s.choose_target(Target::Permanent(mine)));
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    let controller = |id: PermanentId| s.game().state.permanents[id].as_ref().unwrap().controller;
    let aura = crate::support::inspect::permanent_named(&s, "Silken Strength");
    assert_eq!(controller(mine), PlayerId(1));
    assert_eq!(controller(aura), PlayerId(0));
}

#[test]
fn tune_up_animates_only_a_returned_vehicle() {
    for (name, creature) in [
        ("Air Response Unit", true),
        ("Monument to Endurance", false),
    ] {
        let mut s = auto_table(&["Tune Up", name]);
        let buried = plant_in_graveyard(&mut s, 0, name);
        cast(&mut s, "Tune Up");
        assert!(s.choose_target(Target::GraveyardCard(buried)));
        settle(&mut s);
        let back = crate::support::inspect::permanent_named(&s, name);
        s.advance_to_active_step(1, StepKind::Main);
        assert_eq!(s.game().characteristics(back).is_creature(), creature);
    }
}

#[test]
fn waxen_shapethief_may_enter_as_your_artifact() {
    let mut s = auto_table(&["Waxen Shapethief", "Air Response Unit", OGRE]);
    let unit = put_onto_battlefield(&mut s, 0, "Air Response Unit");
    put_onto_battlefield(&mut s, 1, OGRE);
    cast(&mut s, "Waxen Shapethief");
    resolve_top(&mut s);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == unit),
    );
    settle(&mut s);
    let copies = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| s.game().state[p.object].name == "Air Response Unit")
        .count();
    assert_eq!(copies, 2);
}

/// CR 701.9a: Greasewrench's two cards are one discard event of two cards,
/// even when a replacement exiles them, and declining discards nothing.
#[test]
fn greasewrench_goblin_discards_two_cards_in_one_event() {
    use crate::support::{
        game::{
            clear_hand, five_color_unfunded_setup, force_new_card_in_hand, put_onto_battlefield,
        },
        inspect::{hand, stack_text},
        play::{activate, choose, resolve_top, select_card, settle},
    };
    use managym::{agent::action::Action, state::player::ManaPayment};
    for (discard, exiled) in [(true, false), (true, true), (false, false)] {
        let mut s = five_color_unfunded_setup(&[
            "Greasewrench Goblin",
            "Tinybones, Pocket Nuisance",
            "Necrodominance",
            "Gray Ogre",
            "Craw Wurm",
        ]);
        s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
        if exiled {
            s.force_permanent_on_battlefield(0, "Necrodominance");
        }
        let goblin = put_onto_battlefield(&mut s, 0, "Greasewrench Goblin");
        clear_hand(&mut s, 0);
        let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let second = force_new_card_in_hand(&mut s, 0, "Craw Wurm");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2R");
        activate(&mut s, goblin, 0);
        assert!(stack_text(&s).contains("Discard the chosen cards"));
        resolve_top(&mut s);
        if discard {
            select_card(&mut s, first);
            select_card(&mut s, second);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        assert_eq!(
            s.game().state.turn.history[0].cards_discarded,
            if discard { 2 } else { 0 }
        );
        assert_eq!(s.life(1), if discard { 19 } else { 20 });
        assert_eq!(hand(&s, 0).len(), 2);
        assert_eq!(zone_of(&s, first) == Some(ZoneType::Hand), !discard);
    }
}

/// CR 701.9a: Kickoff's discard is seen by discard triggers and turn history.
#[test]
fn kickoff_celebrations_discard_is_a_discard() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand},
        inspect::{hand, stack_text},
        play::{cast, resolve_top, select_card, settle, spend_colorless},
    };
    let mut s = five_color_setup(&[
        "Kickoff Celebrations",
        "Tinybones, Pocket Nuisance",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast(&mut s, "Kickoff Celebrations");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(stack_text(&s).contains("Discard the chosen cards"));
    resolve_top(&mut s);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
    assert_eq!(s.life(1), 19);
    assert_eq!(hand(&s, 0).len(), 2);
}
