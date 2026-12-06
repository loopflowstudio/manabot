//! Tests for cards filed in `src/kld.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::tapped,
    play::{cast_owned, settle, spend_colorless},
};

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
        play::{cast, choose},
    };
    use managym::{
        agent::action::Action,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            game_object::Target,
        },
    };
    // (accept, indestructible, expected life)
    for (accept, indestructible, life) in [(true, false, 23), (false, false, 20), (true, true, 20)]
    {
        let mut s = five_color_setup(&["Noxious Gearhulk", "Agent of Treachery"]);
        let victim = s.force_permanent_on_battlefield(1, "Agent of Treachery");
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
