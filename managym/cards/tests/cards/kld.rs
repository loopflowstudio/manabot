//! Tests for cards filed in `src/kld.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::tapped,
    play::{cast_owned, settle, spend_colorless},
};
use managym::state::card::TextSwap;

#[test]
fn dramatic_reversal_untaps_your_nonland_permanents_only() {
    let mut s = five_color_setup(&["Dramatic Reversal", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let island = s.force_permanent_on_battlefield(0, "Island");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for id in [ogre, ring, island, foe] {
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Dramatic Reversal");
    settle(&mut s);
    assert!(!tapped(&s, ogre));
    assert!(!tapped(&s, ring));
    assert!(tapped(&s, island));
    assert!(tapped(&s, foe));
}

#[test]
fn fumigate_counts_destroyed_creatures_even_when_their_destination_changes() {
    use crate::support::{
        game::set_counters,
        inspect::{card_of, zone_of},
        play::cast,
    };
    use managym::{
        flow::event::GameEvent,
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Fumigate", "Gray Ogre", "Predator Ooze"]);
    let survivor = s.force_permanent_on_battlefield(1, "Predator Ooze");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, foe, CounterKind::Finality, 1);
    let (own, foe) = (card_of(&s, own), card_of(&s, foe));

    for expected_gains in [vec![(20, 22)], vec![]] {
        s.drain_events();
        s.set_player_mana_pool(0, "3WW");
        cast(&mut s, "Fumigate");
        settle(&mut s);
        let gains: Vec<_> = s
            .drain_events()
            .into_iter()
            .filter_map(|event| match event {
                GameEvent::LifeChanged {
                    player: PlayerId(0),
                    old,
                    new,
                    ..
                } => Some((old, new)),
                _ => None,
            })
            .collect();
        assert_eq!(gains, expected_gains);
        s.assert_life(0, 22);
        assert_eq!(zone_of(&s, own), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, foe), Some(ZoneType::Exile));
        assert!(s.game().state.permanents[survivor].is_some());
    }
}

#[test]
fn noxious_gearhulk_gains_the_destroyed_creatures_toughness_only_if_destroyed() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{card_of, zone_of},
        play::{cast, choose},
    };
    use managym::{
        agent::action::Action,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            game_object::Target,
            zone::ZoneType,
        },
    };
    for (accept, indestructible, exile, life) in [
        (true, false, false, 25),
        (false, false, false, 20),
        (true, true, false, 20),
        (true, false, true, 25),
    ] {
        let mut s = five_color_setup(&["Noxious Gearhulk", "Agent of Treachery", "Necrodominance"]);
        let victim = s.force_permanent_on_battlefield(1, "Agent of Treachery");
        let object = card_of(&s, victim);
        if exile {
            s.force_permanent_on_battlefield(1, "Necrodominance");
        }
        until_end_of_turn(
            &mut s,
            victim,
            Modification::ModifyPt {
                power: 0,
                toughness: 2,
            },
        );
        if indestructible {
            until_end_of_turn(
                &mut s,
                victim,
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            );
        }
        cast(&mut s, "Noxious Gearhulk");
        spend_colorless(&mut s);
        for _ in 0..10 {
            let space = s.action_space().clone();
            if space
                .actions
                .iter()
                .any(|a| matches!(a, Action::ChooseTarget { .. }))
            {
                assert!(s.choose_target(Target::Permanent(victim)));
            } else if space
                .actions
                .iter()
                .any(|a| matches!(a, Action::PayCost { .. }))
            {
                if accept {
                    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
                } else {
                    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
                }
            } else if s.game().state.stack_objects.is_empty()
                && s.game().state.pending_triggers.is_empty()
            {
                break;
            } else {
                s.pass_priority();
            }
        }
        settle(&mut s);
        let destroyed = accept && !indestructible;
        assert_eq!(s.game().state.permanents[victim].is_none(), destroyed);
        if destroyed {
            assert_eq!(
                zone_of(&s, object),
                Some(if exile {
                    ZoneType::Exile
                } else {
                    ZoneType::Graveyard
                })
            );
        }
        s.assert_life(0, life);
    }
}

/// Chosen-colour mana and crew on one permanent (CR 702.122a, 601.2h): the
/// mana the Caravan makes names the Caravan on the spell it pays for, and its
/// crew ability's receipt names the creatures tapped for it. Manual offers
/// every creature that can help, and so does auto: it pays only the mana.
#[test]
fn cultivators_caravan_mana_names_the_caravan_and_crew_names_the_tapped_creatures() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, offered_cards, top_activation},
        play::{activate, cast_card, choose, select_card},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::PlayerId,
            mana::Color,
            payment::{Contribution, How, Toward},
            player::ManaPayment,
            stack_object::StackObject,
        },
    };

    for auto in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Cultivator's Caravan",
            "Gray Ogre",
            "Hill Giant",
            "Llanowar Elves",
        ]);
        let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let spell = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        let tapped_by = |s: &crate::support::game::Scenario, objects: &[_]| -> Vec<Contribution> {
            objects
                .iter()
                .map(|permanent| Contribution {
                    object: card_of(s, *permanent),
                    how: How::Tapped,
                    toward: Toward::Crew,
                    after_mana: 0,
                })
                .collect()
        };

        // {G} for Llanowar Elves can only come from the Caravan's green mode.
        cast_card(&mut s, spell);
        let Some(StackObject::Spell(cast)) = s.game().state.stack_objects.last() else {
            panic!("Llanowar Elves is on the stack, auto={auto}")
        };
        let [unit] = cast.spent.mana() else {
            panic!("one mana was spent")
        };
        assert_eq!(unit.color, Color::Green as u8);
        assert_eq!(unit.source.unwrap().object, card_of(&s, caravan));
        assert!(tapped(&s, caravan));
        settle(&mut s);
        // The Elves that resolved is summoning sick, and can still crew.
        let elves = crate::support::inspect::permanent_named(&s, "Llanowar Elves");

        // Crew 3 with a 2/2, a 3/3 and a 1/1: a tapped Vehicle can be crewed.
        activate(&mut s, caravan, 1);
        let mut offered = offered_cards(&s);
        offered.sort();
        let mut expected = vec![card_of(&s, ogre), card_of(&s, giant), card_of(&s, elves)];
        expected.sort();
        assert_eq!(offered, expected, "auto={auto}");
        let (ogre_object, elves_object) = (card_of(&s, ogre), card_of(&s, elves));
        select_card(&mut s, ogre_object);
        // One power is still owed; the reserved Ogre is untapped and no
        // longer offered.
        assert!(!tapped(&s, ogre));
        let mut offered = offered_cards(&s);
        offered.sort();
        let mut expected = vec![card_of(&s, giant), elves_object];
        expected.sort();
        assert_eq!(offered, expected, "auto={auto}");
        // This step offers no payment to preview; the pending decision
        // itself says which creature will tap when the choice completes.
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. })));
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        let [paid] = context.paid.as_slice() else {
            panic!("one creature is reserved, auto={auto}: {:?}", context.paid)
        };
        assert_eq!(paid.phrase, "Gray Ogre will tap when you finish");
        let seen = paid.object.as_ref().unwrap();
        assert_eq!(
            (seen.label.as_str(), seen.display_id),
            (
                "Gray Ogre",
                s.game().state.permanents[ogre].as_ref().unwrap().id.0
            )
        );
        assert!(
            s.game()
                .decision_context(PlayerId(1))
                .unwrap()
                .paid
                .is_empty(),
            "the opponent is not told the acting player's payment"
        );
        // Either second tap is enough. Stop there and keep the third untapped.
        for chosen in [card_of(&s, giant), elves_object] {
            let mut fork = crate::support::play::fork_selecting(&s, chosen);
            choose(&mut fork, |a| matches!(a, Action::PayCost { .. }));
            let ability = top_activation(&fork);
            assert_eq!(
                ability
                    .paid
                    .contributed(How::Tapped, Toward::Crew)
                    .collect::<Vec<_>>(),
                [ogre_object, chosen],
                "auto={auto}"
            );
        }
        select_card(&mut s, elves_object);
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        let crew = [ogre, elves];
        let ability = top_activation(&s);
        assert_eq!(ability.paid.contributions(), tapped_by(&s, &crew));
        assert!(ability.paid.mana().is_empty());
        for creature in [ogre, giant, elves] {
            assert_eq!(
                tapped(&s, creature),
                crew.contains(&creature),
                "auto={auto}"
            );
        }
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(
            context
                .pending
                .iter()
                .any(|line| line.starts_with("Paid with: tapped ") && line.ends_with(" to crew.")),
            "{:?}",
            context.pending
        );
        settle(&mut s);
        assert!(s.game().characteristics(caravan).is_creature());
    }
}

/// Tapped at priority, the Caravan's chosen-colour unit waits in the pool and
/// still names the Caravan on the spell it later pays for, under either
/// payment setting.
#[test]
fn cultivators_caravan_mana_floated_first_still_names_the_caravan() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, top_spell},
        play::{cast_card, choose},
    };
    use managym::{
        agent::action::Action,
        state::{mana::Color, player::ManaPayment},
    };
    for auto in [false, true] {
        let mut s = five_color_unfunded_setup(&["Cultivator's Caravan", "Llanowar Elves"]);
        let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
        let spell = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        s.allow_priority_floats();
        choose(
            &mut s,
            |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == caravan),
        );
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
        assert!(tapped(&s, caravan), "auto={auto}");
        assert_eq!(s.game().state.players[0].mana_pool.total(), 1);

        cast_card(&mut s, spell);
        if s.game().state.stack_objects.is_empty() {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        let [unit] = top_spell(&s).spent.mana() else {
            panic!("one mana was spent, auto={auto}")
        };
        assert_eq!(unit.color, Color::Green as u8);
        assert_eq!(unit.source.unwrap().object, card_of(&s, caravan));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

#[test]
fn authority_checks_entering_control() {
    use crate::support::{inspect::permanent_of, play::resolve_top};
    use managym::flow::event::GameEvent;
    use managym::state::{game_object::PlayerId, stack_object::StackObject};

    for (authority, entrant, should_trigger) in [
        (0, "Gray Ogre", true),
        (1, "Gray Ogre", false),
        (0, "Sol Ring", false),
    ] {
        let mut s = five_color_setup(&["Authority of the Consuls", entrant]);
        s.force_permanent_on_battlefield(authority, "Authority of the Consuls");
        let spell = cast_owned(&mut s, entrant);
        spend_colorless(&mut s);
        let Some(StackObject::Spell(top)) = s.game_mut().state.stack_objects.last_mut() else {
            panic!("expected a permanent spell");
        };
        // The other player takes control before the owner's spell resolves.
        top.controller = PlayerId(1);
        resolve_top(&mut s);
        let id = permanent_of(&s, spell).expect("spell entered the battlefield");
        assert_eq!(
            s.game().state.permanents[id].as_ref().unwrap().controller,
            PlayerId(1)
        );
        assert_eq!(tapped(&s, id), should_trigger);
        assert_eq!([s.life(0), s.life(1)], [20, 20]);
        if !should_trigger {
            assert!(s.game().state.stack_objects.is_empty());
            continue;
        }

        assert!(matches!(
            s.game().state.stack_objects.as_slice(),
            [StackObject::TriggeredAbility(_)]
        ));
        s.drain_events();
        let mut fork = s.clone();
        for branch in [&mut s, &mut fork] {
            resolve_top(branch);
            assert_eq!([branch.life(0), branch.life(1)], [21, 20]);
            assert!(branch.game().state.stack_objects.is_empty());
        }
        let events = s.drain_events();
        assert_eq!(events, fork.drain_events());
        let gains: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                GameEvent::LifeChanged {
                    player, old, new, ..
                } => Some((*player, *old, *new)),
                _ => None,
            })
            .collect();
        assert_eq!(gains, [(PlayerId(0), 20, 21)]);
    }
}

#[test]
fn printed_creature_brazen_scourge() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Brazen Scourge", 3, 3, &[Keyword::Haste]);
}

#[test]
fn foundations_5f_cloudblazer() {
    use crate::support::game::five_color_setup;
    use crate::support::play::enter_and_settle;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cloudblazer"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Cloudblazer");
    s.assert_life(0, 22);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

/// CR 208.3a. The triggered bonus exists before the Vehicle becomes a creature.
#[test]
fn cr_208_3a_veteran_motorist_pumps_a_noncreature_vehicle() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, offered_cards, top_activation},
        play::{activate, resolve_top, selection_command},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        decision::SemanticError,
        search_state::witness,
        state::{
            effect::{Affected, Modification},
            game_object::PlayerId,
            payment::{How, Toward},
            stack_object::StackObject,
        },
    };

    let mut s = five_color_unfunded_setup(&["Veteran Motorist", "Cultivator's Caravan"]);
    let mut motors =
        std::array::from_fn::<_, 2, _>(|_| s.force_permanent_on_battlefield(0, "Veteran Motorist"));
    let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let caravan_object = card_of(&s, caravan);

    activate(&mut s, caravan, 1);
    // Identical untapped Motorists may share the first offer.
    let first_offered = offered_cards(&s)[0];
    motors.sort_by_key(|&motorist| card_of(&s, motorist) != first_offered);
    let [first, second] = motors.map(|motorist| card_of(&s, motorist));
    let premature = Action::PayCost {
        player: PlayerId(0),
    };
    assert!(!s.action_space().actions.contains(&premature));
    let mut forged = s.clone();
    let index = forged.action_space().actions.len();
    forged
        .game_mut()
        .action_space_mut()
        .unwrap()
        .actions
        .push(premature);
    let before = witness(forged.game());
    assert!(forged
        .game_mut()
        .step(index)
        .unwrap_err()
        .0
        .contains("more power"));
    assert_eq!(witness(forged.game()), before);

    let first_tap = selection_command(&s, first);
    let root = s.snapshot();
    let mut replay = s.clone();
    replay.restore(&root);
    for line in [&mut s, &mut replay] {
        line.game_mut()
            .execute_semantic_command(&first_tap)
            .unwrap();
    }
    assert_eq!(witness(s.game()), witness(replay.game()));
    let before = witness(s.game());
    assert!(matches!(
        s.game_mut().execute_semantic_command(&first_tap),
        Err(SemanticError::StaleRevision { .. })
    ));
    assert_eq!(witness(s.game()), before);
    assert!(motors.iter().all(|&motorist| !tapped(&s, motorist)));
    assert!(s.game().state.stack_objects.is_empty());
    let offers = s.game().semantic_decision_frame().unwrap().offers;
    assert!(offers.iter().any(|offer| offer.label == "Finish crewing"));
    assert!(offers
        .iter()
        .any(|offer| offer.label == "Tap Veteran Motorist to crew"));

    for count in [1, 2] {
        let mut line = s.clone();
        if count == 1 {
            crate::support::play::choose(&mut line, |a| matches!(a, Action::PayCost { .. }));
        } else {
            let last_tap = selection_command(&line, second);
            line.game_mut().execute_semantic_command(&last_tap).unwrap();
        }
        assert!(tapped(&line, motors[0]));
        assert_eq!(tapped(&line, motors[1]), count == 2);
        while line.action_space().kind == ActionSpaceKind::OrderTriggers {
            line.step_action(0);
        }
        assert_eq!(line.game().state.stack_objects.len(), count + 1);
        let Some(StackObject::ActivatedAbility(crew)) = line.game().state.stack_objects.first()
        else {
            panic!("crew is below the Motorist triggers")
        };
        assert_eq!(
            crew.paid
                .contributed(How::Tapped, Toward::Crew)
                .collect::<Vec<_>>(),
            [first, second][..count]
        );
        // The trigger doesn't depend on the Motorist surviving.
        line.game_mut()
            .move_object(first, managym::state::zone::ZoneType::Graveyard);
        for _ in 0..count {
            assert!(!line.game().characteristics(caravan).is_creature());
            resolve_top(&mut line);
        }
        assert_eq!(line.game().state.stack_objects.len(), 1);
        top_activation(&line);
        assert!(!line.game().characteristics(caravan).is_creature());
        assert_eq!(
            line.game()
                .state
                .effects
                .as_slice()
                .iter()
                .filter(|record| {
                    record.affected == Affected::Object(caravan_object)
                        && record.modification == Modification::pump(1, 1)
                })
                .count(),
            count
        );
        resolve_top(&mut line);
        let view = line.game().characteristics(caravan);
        assert!(view.is_creature());
        let power = 5 + count as i32;
        assert_eq!(view.pt(), (power, power));
    }
}

#[test]
fn crew_accepts_zero_and_negative_power_if_the_total_can_still_reach_the_cost() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, has_action, offered_cards, top_activation},
        play::{activate, select_card},
    };
    use managym::{
        agent::action::Action,
        state::{
            effect::{Affected, EffectDuration, Modification},
            game_object::PlayerId,
            payment::{How, Toward},
        },
    };
    let mut s = five_color_unfunded_setup(&[
        "Cultivator's Caravan",
        "Hill Giant",
        "Youthful Knight",
        "Gray Ogre",
        "Llanowar Elves",
    ]);
    let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let first = s.force_permanent_on_battlefield(0, "Hill Giant");
    let second = s.force_permanent_on_battlefield(0, "Youthful Knight");
    let zero = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let negative = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let too_negative = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    for (creature, change) in [(zero, -2), (negative, -2), (too_negative, -4)] {
        let object = card_of(&s, creature);
        s.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [Affected::Object(object)],
            Modification::pump(change, 0),
            EffectDuration::EndOfTurn,
        );
    }
    let contributors = [zero, negative, first, second].map(|id| card_of(&s, id));
    activate(&mut s, caravan, 1);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), contributors.len());
    assert!(contributors.iter().all(|id| offered.contains(id)));
    assert!(!offered.contains(&card_of(&s, too_negative)));
    for object in &contributors[..3] {
        select_card(&mut s, *object);
        assert!(!has_action(&s, |action| matches!(
            action,
            Action::PayCost { .. }
        )));
    }
    select_card(&mut s, contributors[3]);
    assert_eq!(
        top_activation(&s)
            .paid
            .contributed(How::Tapped, Toward::Crew)
            .collect::<Vec<_>>(),
        contributors
    );
}

#[test]
fn crew_uses_one_board_before_any_selected_creature_taps() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, has_action, offered_cards, tapped, top_activation},
        play::{activate, select_card},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::Condition,
            card::{CardType, StaticAbility, StaticContinuous, StaticScope},
            effect::Modification,
            payment::{How, Toward},
            predicate::CardPredicate,
        },
    };
    let mut s = five_color_unfunded_setup(&["Cultivator's Caravan", "Llanowar Elves", "Gray Ogre"]);
    let source = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let lord = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ally_object = card_of(&s, ally);
    s.game_mut().state[ally_object].power = Some(1);
    let lord_object = card_of(&s, lord);
    s.game_mut().state[lord_object]
        .statics
        .push(StaticAbility::Continuous(StaticContinuous {
            scope: StaticScope::other_you_control(CardPredicate {
                card_type: Some(CardType::Creature),
                ..Default::default()
            }),
            condition: Some(Condition::not(Condition::SourceTapped)),
            characteristic_defining: false,
            modifications: vec![Modification::pump(1, 0)],
        }));
    assert_eq!(s.game().characteristics(ally).power, 2);
    activate(&mut s, source, 1);
    for (first, last) in [(lord, ally), (ally, lord)] {
        let mut branch = s.clone();
        let [first_object, last_object] = [first, last].map(|id| card_of(&branch, id));
        select_card(&mut branch, first_object);
        assert!(!tapped(&branch, lord) && !tapped(&branch, ally));
        assert_eq!(branch.game().characteristics(ally).power, 2);
        assert_eq!(offered_cards(&branch), [last_object]);
        assert!(!has_action(&branch, |action| matches!(
            action,
            Action::PayCost { .. }
        )));

        let snapshot = branch.snapshot();
        branch.restore(&snapshot);
        select_card(&mut branch, last_object);
        assert!(tapped(&branch, lord) && tapped(&branch, ally));
        assert_eq!(branch.game().characteristics(ally).power, 1);
        assert_eq!(
            top_activation(&branch)
                .paid
                .contributed(How::Tapped, Toward::Crew)
                .collect::<Vec<_>>(),
            [first_object, last_object],
        );
    }
}

#[test]
fn crew_reserves_each_same_named_contributor_by_exact_object() {
    use crate::support::{
        inspect::card_of,
        play::{activate, select_card},
    };
    use managym::state::game_object::PlayerId;

    let mut s = five_color_setup(&["Cultivator's Caravan", "Hill Giant", "Gray Ogre"]);
    let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let giants = [
        s.force_permanent_on_battlefield(0, "Hill Giant"),
        s.force_permanent_on_battlefield(0, "Hill Giant"),
    ];
    // A counter makes both same-name creatures distinct legal offers.
    s.game_mut().state.permanents[giants[1]]
        .as_mut()
        .unwrap()
        .change_counters(managym::state::permanent::CounterKind::PlusOnePlusOne, 1);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, caravan, 1);
    let mut phrases = Vec::new();
    for giant in giants {
        let mut branch = s.clone();
        let object = card_of(&branch, giant);
        select_card(&mut branch, object);
        let snapshot = branch.snapshot();
        branch.restore(&snapshot);
        let context = branch.game().decision_context(PlayerId(0)).unwrap();
        let [entry] = context.paid.as_slice() else {
            panic!("expected one reserved creature");
        };
        let paid = entry.object.as_ref().unwrap();
        assert_eq!(
            paid.display_id,
            branch.game().state.permanents[giant].as_ref().unwrap().id.0
        );
        assert_eq!(
            entry.phrase,
            format!("Hill Giant · #{} will tap when you finish", paid.display_id)
        );
        assert!(
            !branch.game().state.permanents[giant]
                .as_ref()
                .unwrap()
                .tapped
        );
        phrases.push(entry.phrase.clone());
    }
    assert_ne!(phrases[0], phrases[1]);
}

/// The eighth Airship is absent from the count for Authority's replacement
/// (CR 614.12), then present for its triggered ability (CR 603.6a).
#[test]
fn authority_checks_airship_type_before_entry_for_tap_and_after_entry_for_life() {
    use crate::support::{
        game::{deck, Scenario},
        inspect::permanent_of,
        play::enter_and_settle,
    };
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};

    for (others, enters_tapped, creature) in [(6, false, false), (7, false, true), (8, true, true)]
    {
        let deck = deck(&[
            ("Swamp", 40),
            ("Authority of the Consuls", 1),
            ("Phoenix Fleet Airship", 12),
        ]);
        let mut s = Scenario::new(deck.clone(), deck, 7);
        s.advance_to_active_step(0, StepKind::Main);
        s.game_mut().scenario_clear_hand(PlayerId(0));
        s.game_mut().scenario_clear_hand(PlayerId(1));
        s.force_permanent_on_battlefield(1, "Authority of the Consuls");
        for _ in 0..others {
            s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
        }
        let life = s.life(1);
        let entered = enter_and_settle(&mut s, "Phoenix Fleet Airship");
        let id = permanent_of(&s, entered).expect("the Airship entered");
        assert_eq!(s.game().characteristics(id).types.is_creature(), creature);
        assert_eq!(tapped(&s, id), enters_tapped);
        assert_eq!(s.life(1), life + i32::from(creature));
    }
}

#[test]
fn chandra_offers_the_exiled_spell_at_full_cost_or_deals_two() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, pin_top},
        inspect::{has_action, now, zone_of},
        play::{activate, castable, resolve_top, settle},
    };
    use managym::agent::action::Action;
    use managym::state::zone::ZoneType;
    for (top, mana, cast) in [
        ("Gray Ogre", "2R", true),
        ("Gray Ogre", "2R", false),
        ("Gray Ogre", "", false),
        ("Mountain", "2R", false),
    ] {
        let mut s = five_color_setup(&["Chandra, Torch of Defiance", "Gray Ogre"]);
        let chandra = enter_battlefield(&mut s, "Chandra, Torch of Defiance");
        let card = pin_top(&mut s, &[top])[0];
        s.set_player_mana_pool(0, mana);
        let life = s.life(1);
        activate(&mut s, chandra, 0);
        resolve_top(&mut s);
        let candidate = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::SelectCard { .. }));
        assert_eq!(candidate.is_some(), top == "Gray Ogre" && mana == "2R");
        if cast {
            s.step_action(candidate.unwrap());
        }
        settle(&mut s);
        assert_eq!(s.life(1), life - if cast { 0 } else { 2 });
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            usize::from(cast)
        );
        if cast {
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        } else {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
            s.set_player_mana_pool(0, "2R");
            assert!(!castable(&mut s, card), "the cast window is over");
            let card = now(&s, card);
            assert!(!has_action(
                &s,
                |a| matches!(a, Action::PlayLand { object, .. } if *object == card)
            ));
        }
    }
}

#[test]
fn chandra_ignores_sorcery_timing_but_not_cast_restrictions_and_allows_cleave() {
    use crate::support::{
        game::pin_top,
        inspect::{card_of, now, top_spell, zone_of},
        play::{activate, choose, resolve_top},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{card::SpellProfile, player::ManaPayment, zone::ZoneType},
    };

    for restricted in [false, true] {
        let mut s = five_color_setup(&[
            "Chandra, Torch of Defiance",
            "Path of Peril",
            "Gray Ogre",
            "Drannith Magistrate",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let walker = s.force_permanent_on_battlefield(0, "Chandra, Torch of Defiance");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre = card_of(&s, ogre);
        if restricted {
            s.force_permanent_on_battlefield(1, "Drannith Magistrate");
        }
        let path = pin_top(&mut s, &["Path of Peril"])[0];
        // Only the cleave cost is affordable. The sorcery is offered during
        // resolution, when the active player does not have priority.
        s.set_player_mana_pool(0, "4WB");
        activate(&mut s, walker, 0);
        resolve_top(&mut s);
        if restricted {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            s.assert_life(1, 18);
            assert_eq!(zone_of(&s, path), Some(ZoneType::Exile));
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
        } else {
            let exiled = now(&s, path);
            choose(
                &mut s,
                |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Swapped(TextSwap::Cleave), .. } if *object == exiled),
            );
            assert_eq!(top_spell(&s).spent.mana().len(), 6);
            settle(&mut s);
            s.assert_life(1, 20);
            assert_eq!(zone_of(&s, path), Some(ZoneType::Graveyard));
            assert_eq!(
                zone_of(&s, ogre),
                Some(ZoneType::Graveyard),
                "cleave destroys the three-mana creature"
            );
        }
    }
}

#[test]
fn chandra_emblem_is_the_source_of_its_targeted_damage() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::{card_of, now, offered_targets_with_aliases, zone_of},
        play::{activate, cast_card, pass_until, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::event::GameEvent,
        state::{
            card::{SourceQuality, StaticAbility},
            game_object::{PlayerId, Target},
            mana::Color,
            permanent::CounterKind,
            player::ManaPayment,
            stack_object::StackObject,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Chandra, Torch of Defiance", "Gray Ogre", "Counterspell"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let walker = s.force_permanent_on_battlefield(0, "Chandra, Torch of Defiance");
    set_counters(&mut s, walker, CounterKind::Loyalty, 7);
    activate(&mut s, walker, 3);
    settle(&mut s);
    let emblem = s
        .game()
        .state
        .zones
        .top(ZoneType::Command, PlayerId(0))
        .unwrap();
    let [colorless_protection, red_protection] = [Color::Colorless, Color::Red].map(|color| {
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        s.game_mut().state[card]
            .statics
            .push(StaticAbility::Protection(SourceQuality::Color(color)));
        Target::Permanent(ogre)
    });
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = offered_targets_with_aliases(&s);
    assert!(!offered.contains(&colorless_protection));
    assert!(offered.contains(&red_protection));

    for countered in [false, true] {
        let mut branch = s.clone();
        assert!(branch.choose_target(Target::Player(PlayerId(1))));
        assert!(matches!(
            branch.game().state.stack_objects.as_slice(),
            [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
        ));
        if countered {
            branch.pass_priority();
            cast_card(&mut branch, counter);
            assert!(branch.choose_target(Target::StackSpell(now(&branch, ogre))));
            resolve_top(&mut branch);
            assert_eq!(zone_of(&branch, ogre), Some(ZoneType::Graveyard));
            branch.assert_life(1, 20);
        }
        resolve_top(&mut branch);
        branch.assert_life(1, 15);
        if !countered {
            assert_eq!(zone_of(&branch, ogre), Some(ZoneType::Stack));
        }
        assert!(branch
            .game()
            .state
            .events
            .iter()
            .any(|event| matches!(event,
            GameEvent::DamageDealt {source: Some(source), amount: 5, ..} if *source == emblem)));
    }
}

#[test]
fn chandras_red_mana_uses_the_stack_and_her_damage_targets_a_creature() {
    use crate::support::{
        game::{enter_battlefield, force_new_card_in_hand},
        inspect::{card_of, counters_of, zone_of},
        play::{activate, cast_card, cast_owned, choose, choose_mode, offers_ability},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            mana::Mana,
            permanent::CounterKind,
            player::ManaPayment,
            stack_object::StackObject,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&[
        "Chandra, Torch of Defiance",
        "Gray Ogre",
        "Opt",
        "Sublime Epiphany",
    ]);
    let chandra = enter_battlefield(&mut s, "Chandra, Torch of Defiance");

    for (active, step) in [(0, StepKind::Upkeep), (1, StepKind::Main)] {
        let mut branch = s.clone();
        branch.advance_to_active_step(active, step);
        if active == 1 {
            branch.pass_priority();
        }
        assert_eq!(branch.action_space().player, Some(PlayerId(0)));
        assert!(!offers_ability(&mut branch, chandra, 1));
    }
    let mut responding = s.clone();
    cast_owned(&mut responding, "Opt");
    assert!(!offers_ability(&mut responding, chandra, 1));

    s.set_player_mana_pool(0, "");
    assert!(offers_ability(&mut s, chandra, 1));
    activate(&mut s, chandra, 1);
    let [ability @ StackObject::ActivatedAbility(_)] = s.game().state.stack_objects.as_slice()
    else {
        panic!("loyalty mana uses the stack")
    };
    let target = ability.as_target();
    assert_eq!(s.game().state.players[0].mana_pool.mana(), &Mana::default());

    let mut countered = s.clone();
    countered.pass_priority();
    let counter = force_new_card_in_hand(&mut countered, 1, "Sublime Epiphany");
    countered.game_mut().mana_payment[1] = ManaPayment::Auto;
    countered.set_player_mana_pool(1, "4UU");
    cast_card(&mut countered, counter);
    choose_mode(&mut countered, 1);
    if countered.action_space().kind == ActionSpaceKind::Modal {
        choose(&mut countered, |a| matches!(a, Action::Decline { .. }));
    }
    assert!(countered.choose_target(target));
    settle(&mut countered);
    assert_eq!(countered.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(counters_of(&countered, chandra, CounterKind::Loyalty), 5);
    assert!(!offers_ability(&mut countered, chandra, 1));
    assert!(!offers_ability(&mut countered, chandra, 0));

    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("RR")
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let object = card_of(&s, ogre);
    activate(&mut s, chandra, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

/// Chandra's +1 may cast the exiled card's Adventure during resolution; the
/// Adventure resolves into exile and Chandra deals no damage. Giant Killer
/// stands in for Order of Midnight.
#[test]
fn chandra_casts_the_exiled_cards_adventure() {
    use crate::support::{
        game::{enter_battlefield, pin_top},
        inspect::{now, permanent_of, zone_of},
        play::{activate, choose, resolve_top},
    };
    use managym::{
        agent::action::Action,
        state::{card::SpellProfile, game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Chandra, Torch of Defiance", "Giant Killer", "Craw Wurm"]);
    let chandra = enter_battlefield(&mut s, "Chandra, Torch of Defiance");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_card = managym_test_support::inspect::card_of(&s, wurm);
    let killer = pin_top(&mut s, &["Giant Killer"])[0];
    s.set_player_mana_pool(0, "2W");
    activate(&mut s, chandra, 0);
    resolve_top(&mut s);
    let killer = now(&s, killer);
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Adventure, .. } if *object == killer),
    );
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    s.assert_life(1, 20);
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, killer), Some(ZoneType::Exile));
    assert!(permanent_of(&s, killer).is_none());
}

#[test]
fn cultivators_caravan_crewing_retains_printed_pt_and_no_creature_types() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, until_end_of_turn},
        inspect::{card_of, permanent_of, zone_of},
        play::{activate, cast, choose, pass_until, pay_rest, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{effect::Modification, game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&[
        "Cultivator's Caravan",
        "Gray Ogre",
        "Hill Giant",
        "Impact Tremors",
        "Copy Artifact",
        "Abrade",
    ]);
    let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let second = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Impact Tremors");
    assert!(!s.game().characteristics(caravan).is_creature());

    activate(&mut s, caravan, 1);
    for permanent in [ogre, giant] {
        let object = card_of(&s, permanent);
        select_card(&mut s, object);
    }
    pay_rest(&mut s);
    settle(&mut s);
    assert!(tapped(&s, ogre) && tapped(&s, giant));
    let view = s.game().characteristics(caravan);
    assert!(view.is_creature() && view.types.is_artifact());
    assert_eq!(view.subtypes, ["Vehicle"]);
    assert_eq!(view.pt(), (5, 5));
    s.assert_life(1, 20);

    let copy = cast(&mut s, "Copy Artifact");
    crate::support::play::spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let source = card_of(&s, caravan);
    assert!(s.choose_target(Target::Permanent(caravan)));
    settle(&mut s);
    let view = s.game().characteristics(permanent_of(&s, copy).unwrap());
    assert!(view.has_subtype("Vehicle") && !view.is_creature());

    until_end_of_turn(
        &mut s,
        caravan,
        Modification::SetBasePt {
            power: Some(4),
            toughness: Some(4),
        },
    );
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .tapped = false;
    activate(&mut s, caravan, 1);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let object = card_of(&s, giant);
        select_card(&mut s, object);
        pay_rest(&mut s);
    }
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(caravan).pt(),
        (4, 4),
        "crewing again does not overwrite set P/T"
    );

    clear_summoning_sickness(&mut s, caravan);
    activate(&mut s, second, 1);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, source);
        pay_rest(&mut s);
    }
    settle(&mut s);
    assert!(tapped(&s, caravan));
    assert!(s.game().characteristics(second).is_creature());

    cast(&mut s, "Abrade");
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert!(s.choose_target(Target::Permanent(caravan)));
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[ogre].is_some());
    assert!(s.game().state.permanents[giant].is_some());
}

#[test]
fn cultivators_caravan_crews_in_the_attack_and_block_priority_windows() {
    use crate::support::{
        game::{clear_summoning_sickness, Scenario},
        inspect::{card_of, has_action},
        play::{activate, attack_with, pay_rest, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::game_object::PlayerId,
    };
    let names = &["Cultivator's Caravan", "Gray Ogre", "Hill Giant"];
    let crew = |s: &mut Scenario, caravan, giant| {
        activate(s, caravan, 1);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let object = card_of(s, giant);
            select_card(s, object);
            pay_rest(s);
        }
        settle(s);
    };

    for (animate, ready, attacks) in [
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let mut s = five_color_setup(names);
        let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        if ready {
            clear_summoning_sickness(&mut s, caravan);
        }
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        if animate {
            crew(&mut s, caravan, giant);
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert_eq!(
                s.game().state.turn.current_step_kind(),
                StepKind::BeginningOfCombat
            );
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        assert_eq!(
            has_action(
                &s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == caravan)
            ),
            attacks
        );
    }

    let mut s = five_color_setup(names);
    let caravan = s.force_permanent_on_battlefield(1, "Cultivator's Caravan");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    assert_eq!(
        s.game().state.turn.current_step_kind(),
        StepKind::DeclareAttackers
    );
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    crew(&mut s, caravan, giant);
    assert_eq!(
        s.game().state.turn.current_step_kind(),
        StepKind::DeclareAttackers
    );
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(has_action(
        &s,
        |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
        if *blocker == caravan && *attacker == ogre)
    ));
}

/// Crew 1 lets a summoning-sick creature animate Smuggler's Copter; when it
/// attacks, declining the loot skips both the draw and the discard.
#[test]
fn smugglers_copter_crews_with_a_sick_creature_and_loots_on_attack() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{hand, offered_cards},
        play::{activate, attack_with, choose_mode, pass_until, select_card},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    for loot in [false, true] {
        let mut s = five_color_setup(&["Smuggler's Copter", "Llanowar Elves"]);
        let copter = s.force_permanent_on_battlefield(0, "Smuggler's Copter");
        clear_summoning_sickness(&mut s, copter);
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, copter, 0);
        let offered = offered_cards(&s);
        select_card(&mut s, offered[0]);
        settle(&mut s);
        assert!(tapped(&s, elves));
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, copter);
        let before = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::Modal);
        if loot {
            choose_mode(&mut s, 0);
            let offered = offered_cards(&s);
            select_card(&mut s, offered[0]);
            assert_eq!(hand(&s, 0).len(), before);
        } else {
            choose_mode(&mut s, 1);
            assert_eq!(hand(&s, 0).len(), before);
        }
    }
}

/// Crew 1 may be paid with a creature whose power exceeds the requirement
/// (CR 702.122a): a power-3 creature crews Smuggler's Copter.
#[test]
fn smugglers_copter_may_be_overpaid_with_a_larger_crew() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::offered_cards,
        play::{activate, select_card, settle},
    };
    let mut s = five_color_setup(&["Smuggler's Copter", "Gray Ogre"]);
    let copter = s.force_permanent_on_battlefield(0, "Smuggler's Copter");
    clear_summoning_sickness(&mut s, copter);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, copter, 0);
    let offered = offered_cards(&s);
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert!(tapped(&s, ogre));
}

/// Smuggler's Copter says "attacks or blocks": crewed on the opponent's turn
/// after attackers are declared, it blocks and its controller may loot.
#[test]
fn smugglers_copter_loots_when_it_blocks() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{hand, offered_cards},
        play::{activate, attack_with, choose, choose_mode, pass_until, select_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::game_object::PlayerId,
    };
    let mut s = five_color_setup(&["Smuggler's Copter", "Llanowar Elves", "Gray Ogre"]);
    let copter = s.force_permanent_on_battlefield(1, "Smuggler's Copter");
    clear_summoning_sickness(&mut s, copter);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.pass_priority();
    activate(&mut s, copter, 0);
    let offered = offered_cards(&s);
    select_card(&mut s, offered[0]);
    settle(&mut s);
    assert!(tapped(&s, elves));
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        choose(&mut s, |a| match a {
            Action::DeclareBlocker {
                blocker,
                attacker: Some(attacker),
                ..
            } => *blocker == copter && *attacker == ogre,
            _ => false,
        });
    }
    let before = hand(&s, 1).len();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    select_card(&mut s, offered[0]);
    assert_eq!(hand(&s, 1).len(), before);
}

/// Gearseeker Serpent's affinity lowers its cost to the {U}{U} floor.
#[test]
fn gearseeker_serpent_affinity_stops_at_the_colored_floor() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        play::castable,
    };
    for (artifacts, cheap) in [(4, false), (5, true), (7, true)] {
        let mut s = five_color_unfunded_setup(&[
            "Gearseeker Serpent",
            "Phoenix Fleet Airship",
            "Smuggler's Copter",
        ]);
        for i in 0..artifacts {
            s.force_permanent_on_battlefield(
                0,
                if i < 4 {
                    "Phoenix Fleet Airship"
                } else {
                    "Smuggler's Copter"
                },
            );
        }
        let serpent = move_to_hand(&mut s, "Gearseeker Serpent");
        s.set_player_mana_pool(0, "UU");
        s.allow_priority_floats();
        assert_eq!(castable(&mut s, serpent), cheap, "{artifacts} artifacts");
    }
}

/// Blossoming Defense gives +2/+2 and hexproof until end of turn, so an
/// opposing targeted spell can no longer pick the creature.
#[test]
fn blossoming_defense_pumps_and_grants_hexproof() {
    use crate::support::{game::force_new_card_in_hand, play::cast_card};
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Blossoming Defense", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Blossoming Defense");
    cast_card(&mut s, spell);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (4, 4));
    assert!(c.keywords.has(Keyword::Hexproof));
}

#[test]
fn blossoming_defense_hexproof_stops_an_opposing_removal_spell() {
    use crate::support::{game::force_new_card_in_hand, inspect::offered_targets, play::cast_card};
    use managym::state::game_object::{PlayerId, Target};

    let mut s = five_color_setup(&["Blossoming Defense", "Lightning Bolt", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = force_new_card_in_hand(&mut s, 0, "Blossoming Defense");
    cast_card(&mut s, spell);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    if s.action_space().player != Some(PlayerId(1)) {
        s.pass_priority();
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.set_player_mana_pool(1, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    let offered = offered_targets(&s);
    assert!(!offered.contains(&Target::Permanent(ogre)), "hexproof");
    assert!(offered.contains(&Target::Permanent(other)));
}

/// Gearseeker Serpent's total cost is locked in before payment: sacrificing a
/// Treasure for mana while paying does not raise it, and the serpent is on the
/// stack once paid. After being blocked, its unblockable ability does not
/// remove the blocker.
#[test]
fn gearseeker_serpent_locks_its_cost_before_paying_and_cannot_unblock() {
    use crate::support::{
        game::{
            clear_summoning_sickness, combat_priority_setup, five_color_unfunded_setup,
            move_to_hand,
        },
        play::{activate, attack_with, cast_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::game_object::PlayerId,
    };
    let mut s = five_color_unfunded_setup(&[
        "Gearseeker Serpent",
        "Phoenix Fleet Airship",
        "Smuggler's Copter",
    ]);
    s.force_permanent_on_battlefield(0, "Phoenix Fleet Airship");
    s.force_permanent_on_battlefield(0, "Smuggler's Copter");
    s.game_mut()
        .create_token("token.treasure", PlayerId(0))
        .expect("treasure");
    let serpent = move_to_hand(&mut s, "Gearseeker Serpent");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.set_player_mana_pool(0, "UU1");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, serpent);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Gearseeker Serpent")
            .len(),
        1
    );

    let mut s = combat_priority_setup(&["Gearseeker Serpent", "Gray Ogre"]);
    let serpent = s.force_permanent_on_battlefield(0, "Gearseeker Serpent");
    clear_summoning_sickness(&mut s, serpent);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, serpent);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.set_player_mana_pool(0, "5U");
    activate(&mut s, serpent, 0);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        s.battlefield_permanents_named(1, "Gray Ogre").is_empty(),
        "the blocked serpent still dealt damage to its blocker"
    );
    let _ = Action::PassPriority {
        player: PlayerId(0),
    };
}

/// 2016-09-20 rulings: the upkeep trigger checks for three artifacts when it
/// would trigger and again as it resolves.
#[test]
fn inventors_fair_checks_artifacts_twice_for_life() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::card_of,
        play::settle,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    for (artifacts, removed, life) in [(2, false, 20), (3, false, 21), (3, true, 20)] {
        let mut s = five_color_setup(&["Inventors' Fair", "Sol Ring"]);
        s.force_permanent_on_battlefield(1, "Inventors' Fair");
        let rings: Vec<_> = (0..artifacts)
            .map(|_| s.force_permanent_on_battlefield(1, "Sol Ring"))
            .collect();
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(!s.game().state.stack_objects.is_empty(), artifacts == 3);
        if removed {
            let ring = card_of(&s, rings[0]);
            move_card(&mut s, ring, ZoneType::Graveyard);
        }
        settle(&mut s);
        s.assert_life(1, life);
    }
}

/// 2016-09-20 ruling: the search ability counts artifacts only as it is
/// activated.
#[test]
fn inventors_fair_searches_even_if_artifacts_leave() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, library_card, now, zone_of},
        play::{activate, offers_ability, pass_until, select_card, settle, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Inventors' Fair", "Sol Ring"]);
    let fair = s.force_permanent_on_battlefield(0, "Inventors' Fair");
    let rings = [0, 1, 2].map(|_| s.force_permanent_on_battlefield(0, "Sol Ring"));
    let found = library_card(&s, 0, "Sol Ring");
    s.set_player_mana_pool(0, "4");
    assert!(offers_ability(&mut s, fair, 0));
    activate(&mut s, fair, 0);
    spend_colorless(&mut s);
    for ring in rings {
        let ring = card_of(&s, ring);
        move_card(&mut s, ring, ZoneType::Graveyard);
    }
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, found)), Some(ZoneType::Hand));
}

/// Skysovereign hits an opposing creature on entering (while still a
/// non-creature Vehicle) and becomes a creature only once crewed with power 3.
#[test]
fn skysovereign_shoots_on_entering_and_crews_with_power_three() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, choose, enter_until_target, offers_ability, select_card, settle},
    };
    use managym::{agent::action::Action, state::game_object::Target};
    let mut s = five_color_setup(&["Skysovereign, Consul Flagship", "Gray Ogre", "Hill Giant"]);
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, giant);
    clear_summoning_sickness(&mut s, ogre);
    enter_until_target(&mut s, "Skysovereign, Consul Flagship");
    assert!(s.choose_target(Target::Permanent(foe)));
    settle(&mut s);
    assert!(s.game().state.permanents[foe].is_none());
    let ship = s.battlefield_permanents_named(0, "Skysovereign, Consul Flagship")[0];
    assert!(!s.game().characteristics(ship).is_creature());
    let crew = s.game().characteristics(ship).activated_abilities.len() - 1;
    assert!(offers_ability(&mut s, ship, crew));
    activate(&mut s, ship, crew);
    let rider = crate::support::inspect::card_of(&s, giant);
    select_card(&mut s, rider);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(s.game().characteristics(ship).is_creature());
}
