//! Modern Horizons 2 card behavior.

#[test]
fn foundations_5d_vile_entomber() {
    use managym::state::zone::ZoneType;
    crate::assert_required_library_search("Vile Entomber", ZoneType::Graveyard);
}

#[test]
fn cr_606_5_carth_changes_positive_and_negative_loyalty_costs() {
    use crate::support::{
        game::{five_color_setup, set_counters, until_end_of_turn},
        inspect::has_action,
        play::{activate, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            card::CardType, effect::Modification, game_object::Target, permanent::CounterKind,
        },
    };

    let mut s = five_color_setup(&["Carth the Lion", "Chandra, Flameshaper", "Bear Cub"]);
    s.force_permanent_on_battlefield(0, "Carth the Lion");
    let walker = s.force_permanent_on_battlefield(0, "Chandra, Flameshaper");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    set_counters(&mut s, walker, CounterKind::Loyalty, 3);
    let mut plus = s.clone();
    activate(&mut plus, walker, 1);
    assert!(plus.choose_target(Target::Permanent(bear)));
    assert_eq!(
        plus.game().state.permanents[walker]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Loyalty),
        5
    );

    let mut nonplaneswalker = s.clone();
    until_end_of_turn(
        &mut nonplaneswalker,
        walker,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    activate(&mut nonplaneswalker, walker, 1);
    assert!(nonplaneswalker.choose_target(Target::Permanent(bear)));
    assert_eq!(
        nonplaneswalker.game().state.permanents[walker]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Loyalty),
        4
    );

    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 2, .. } if *permanent == walker)
    ));
    activate(&mut s, walker, 2);
    crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(
        s.game().state.permanents[walker].is_none(),
        "the cost removed all three loyalty"
    );
    settle(&mut s);
}

#[test]
fn cr_606_5_locked_loyalty_cost_survives_carth_changing_control_or_leaving() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card, move_to_hand, set_counters},
        inspect::{card_of, top_activation},
        play::{activate, pay_rest},
    };
    use managym::{
        flow::{event::GameEvent, game::PendingChoice, payment::CostComponent},
        state::{
            card::{ActivatedAbilityDefinition, LoyaltyCost},
            effect::{Affected, EffectDuration, Modification},
            game_object::PlayerId,
            mana::ManaCost,
            permanent::CounterKind,
            zone::ZoneType,
        },
    };

    for (printed, removed, delta) in [(-3, 1, -1), (-1, 2, 0)] {
        let mut s = five_color_unfunded_setup(&["Carth the Lion", "Chandra, Flameshaper"]);
        let carth = s.force_permanent_on_battlefield(0, "Carth the Lion");
        let walker = s.force_permanent_on_battlefield(0, "Chandra, Flameshaper");
        let walker_object = card_of(&s, walker);
        s.force_permanent_on_battlefield(0, "Mountain");
        move_to_hand(&mut s, "Forest");
        move_to_hand(&mut s, "Swamp");
        set_counters(&mut s, walker, CounterKind::Loyalty, 5);
        s.game_mut().state[walker_object].activated_abilities = vec![ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{R}"),
            costs: vec![
                managym::state::ability::PaymentCost::Loyalty(LoyaltyCost::Fixed(printed)),
                managym::state::ability::PaymentCost::Discard,
                managym::state::ability::PaymentCost::AddCounters {
                    kind: CounterKind::Loyalty,
                    count: 2,
                },
                managym::state::ability::PaymentCost::remove_counters(
                    CounterKind::Loyalty,
                    removed,
                ),
            ],
            ..Default::default()
        }];
        activate(&mut s, walker, 0);
        let Some(PendingChoice::Pay { payment, .. }) = &s.game().pending_choice else {
            panic!("expected locked mana payment");
        };
        let value = serde_json::to_value(payment).unwrap();
        assert!(payment.owed.contains(&CostComponent::Loyalty(delta)));
        assert!(value["owed"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!({"Loyalty": delta})));

        let mut fork = s.clone();
        fork.restore(&s.snapshot());
        let carth_object = card_of(&s, carth);
        move_card(&mut s, carth_object, ZoneType::Graveyard);
        fork.game_mut().apply_continuous(
            None,
            PlayerId(1),
            [Affected::Object(carth_object)],
            Modification::Control,
            EffectDuration::EndOfTurn,
        );
        assert_eq!(
            fork.game().state.permanents[carth]
                .as_ref()
                .unwrap()
                .controller,
            PlayerId(1),
        );
        for s in [&mut s, &mut fork] {
            pay_rest(s);
            assert_eq!(top_activation(s).loyalty_change, Some(delta));
            assert_eq!(
                s.game().state.permanents[walker]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::Loyalty),
                5 + delta
            );
            assert!(s.game_mut().drain_events().iter().any(|event| matches!(
                event,
                GameEvent::LoyaltyAbilityActivated { counters_removed, .. }
                    if *counters_removed == delta.unsigned_abs()
            )));
        }
    }
}

#[test]
fn cr_606_5_combined_loyalty_cost_sets_offers_and_trigger_thresholds() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{card_of, hand, has_action, top_activation},
        play::{activate, choose_mode, settle},
    };
    use managym::{
        agent::action::Action,
        flow::event::GameEvent,
        state::{
            card::{ActivatedAbilityDefinition, LoyaltyCost},
            permanent::CounterKind,
        },
    };

    for (symbol, starting, removed, delta) in [
        (LoyaltyCost::Fixed(-3), 2, 1, -1),
        (LoyaltyCost::Fixed(-1), 1, 2, 0),
        (LoyaltyCost::MinusX, 2, 1, -1),
    ] {
        let mut s = five_color_setup(&[
            "Carth the Lion",
            "Chandra, Flameshaper",
            "Way of the Mind Sculptor",
        ]);
        s.force_permanent_on_battlefield(0, "Carth the Lion");
        s.force_permanent_on_battlefield(0, "Way of the Mind Sculptor");
        let walker = s.force_permanent_on_battlefield(0, "Chandra, Flameshaper");
        let object = card_of(&s, walker);
        set_counters(&mut s, walker, CounterKind::Loyalty, starting);
        s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![
                managym::state::ability::PaymentCost::Loyalty(symbol),
                managym::state::ability::PaymentCost::AddCounters {
                    kind: CounterKind::Loyalty,
                    count: 2,
                },
                managym::state::ability::PaymentCost::remove_counters(
                    CounterKind::Loyalty,
                    removed,
                ),
            ],
            ..Default::default()
        }];
        s.game_mut().scenario_refresh_priority().unwrap();
        let offered = |a: &Action| {
            matches!(
                a,
                Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == walker
            )
        };
        assert!(has_action(&s, offered));
        s.game_mut().drain_events();
        let cards = hand(&s, 0).len();
        activate(&mut s, walker, 0);
        if symbol == LoyaltyCost::MinusX {
            let values = s
                .action_space()
                .actions
                .iter()
                .filter_map(|action| match action {
                    Action::ChooseMode { mode, .. } => Some(*mode),
                    _ => None,
                });
            assert_eq!(values.collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
            choose_mode(&mut s, 3);
        }
        assert_eq!(top_activation(&s).loyalty_change, Some(delta));
        assert_eq!(
            s.game().state.permanents[walker]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::Loyalty),
            starting + delta
        );
        let events = s.game_mut().drain_events();
        assert!(!events.iter().any(|event| matches!(
            event,
            GameEvent::CountersPut { permanent, kind: CounterKind::Loyalty, .. }
                if *permanent == walker
        )));
        assert_eq!(
            events
                .iter()
                .filter_map(|event| match event {
                    GameEvent::LoyaltyAbilityActivated {
                        source_object,
                        counters_removed,
                        ..
                    } if *source_object == object => Some(*counters_removed),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            [delta.unsigned_abs()]
        );
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), cards);
        assert!(!has_action(&s, offered));
    }
}

/// Tireless Provisioner makes a Food or a Treasure, as chosen, whenever a land
/// enters under its controller.
#[test]
fn tireless_provisioner_makes_the_chosen_token_on_landfall() {
    use crate::support::{
        game::five_color_setup,
        play::{choose_mode, settle},
    };
    for (mode, token) in [(0, "Food Token"), (1, "Treasure Token")] {
        let mut s = five_color_setup(&["Tireless Provisioner", "Forest"]);
        s.force_permanent_on_battlefield(0, "Tireless Provisioner");
        s.game_mut().scenario_refresh_priority().unwrap();
        let forest = crate::support::inspect::library_card(&s, 0, "Forest");
        crate::support::game::move_card(
            &mut s,
            forest,
            managym::state::zone::ZoneType::Battlefield,
        );
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::pass_until(&mut s, managym::agent::action::ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, token).len(), 1, "{token}");
        let other = if mode == 0 {
            "Treasure Token"
        } else {
            "Food Token"
        };
        assert!(s.battlefield_permanents_named(0, other).is_empty());
    }
}

#[test]
fn carth_modifiers_stack_and_the_combined_payment_is_replaced_once() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, counters_of, permanent_of},
        play::{activate, cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{
        card::{CardType, ReplacementEffect},
        game_object::Target,
        permanent::CounterKind,
        predicate::CardPredicate,
    };

    for replace in [false, true] {
        let mut s = five_color_setup(&[
            "Carth the Lion",
            "Sakashima of a Thousand Faces",
            "Chandra, Flameshaper",
            "Gray Ogre",
        ]);
        let carth = s.force_permanent_on_battlefield(0, "Carth the Lion");
        let walker = enter_battlefield(&mut s, "Chandra, Flameshaper");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if replace {
            // A replacement that applies to placement from costs as well as effects.
            let source = card_of(&s, ogre);
            s.game_mut().state[source].replacement_effects.push(
                ReplacementEffect::ModifyCounters {
                    controlled_by: managym::state::ability::Actor::You,
                    effects_only: false,
                    kind: Some(CounterKind::Loyalty),
                    predicate: CardPredicate {
                        card_type: Some(CardType::Planeswalker),
                        ..Default::default()
                    },
                    multiplier: 2,
                    additional: 1,
                    who: managym::state::ability::Actor::AnyPlayer,
                },
            );
        }
        let copy = cast(&mut s, "Sakashima of a Thousand Faces");
        spend_colorless(&mut s);
        assert_eq!(
            s.game().state.stack_objects.len(),
            1,
            "{:?}",
            s.action_space()
        );
        resolve_top(&mut s);
        let offer = format!("{:?}", s.action_space());
        assert!(s.choose_target(Target::Permanent(carth)), "{offer}");
        settle(&mut s);
        let copied = permanent_of(&s, copy).unwrap();
        assert_eq!(s.game().characteristics(copied).name, "Carth the Lion");

        let starting = counters_of(&s, walker, CounterKind::Loyalty);
        activate(&mut s, walker, 1);
        assert!(s.choose_target(Target::Permanent(ogre)));
        let added = if replace { 7 } else { 3 };
        assert_eq!(
            counters_of(&s, walker, CounterKind::Loyalty),
            starting + added
        );
    }
}

#[test]
fn power_depot_restricts_mana_and_moves_its_counters_as_a_land() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, set_counters},
        inspect::{card_of, counters_of, permanent_named},
        play::{activate, choose, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, target::Target},
    };

    let mut s = five_color_setup(&["Power Depot", "Arcbound Ravager"]);
    move_to_hand(&mut s, "Power Depot");
    choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
    settle(&mut s);
    let depot = permanent_named(&s, "Power Depot");
    assert_eq!(counters_of(&s, depot, CounterKind::PlusOnePlusOne), 1);
    let view = s.game().characteristics(depot);
    assert!(view.activated_abilities[1]
        .mana_choices()
        .unwrap()
        .iter()
        .all(|mana| {
            let (class, _) = mana.amounts_by_class().nth(1).unwrap();
            class.unwrap().restriction.as_ref().unwrap().describe()
                == "artifact spells or abilities of artifacts"
        }));
    drop(view);
    // The Depot dies as a noncreature land, and the counters moved are those
    // it last had (CR 603.10a). The Ravager is the only artifact creature.
    set_counters(&mut s, depot, CounterKind::PlusOnePlusOne, 3);
    let ravager = s.force_permanent_on_battlefield(0, "Arcbound Ravager");
    set_counters(&mut s, ravager, CounterKind::PlusOnePlusOne, 1);
    let card = card_of(&s, depot);
    activate(&mut s, ravager, 0);
    select_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ravager)));
    resolve_top(&mut s);
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    // One it had, three from the Depot, one for the sacrifice.
    assert_eq!(counters_of(&s, ravager, CounterKind::PlusOnePlusOne), 5);
}

#[test]
fn power_depot_is_only_ever_a_land_play() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{can_cast, can_play_land},
    };

    let mut s = five_color_setup(&["Power Depot"]);
    let depot = move_to_hand(&mut s, "Power Depot");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, depot));
    assert!(!can_cast(&s, depot));
}

#[test]
fn power_depot_killed_by_minus_counters_passes_on_its_plus_counters() {
    use crate::support::{
        game::{animate, five_color_setup, set_counters},
        inspect::counters_of,
        play::{resolve_top, settle},
    };
    use managym::state::{permanent::CounterKind, target::Target};

    let mut s = five_color_setup(&["Power Depot", "Arcbound Ravager"]);
    let ravager = s.force_permanent_on_battlefield(0, "Arcbound Ravager");
    set_counters(&mut s, ravager, CounterKind::PlusOnePlusOne, 1);
    let depot = s.force_permanent_on_battlefield(0, "Power Depot");
    animate(&mut s, depot);
    set_counters(&mut s, depot, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, depot, CounterKind::MinusOneMinusOne, 2);
    // State-based actions: toughness 0 (CR 704.5f).
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(s.game().state.permanents[depot].is_none());
    assert!(s.choose_target(Target::Permanent(ravager)));
    resolve_top(&mut s);
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, ravager, CounterKind::PlusOnePlusOne), 3);
}

/// CR 702.43a: moving the counters is a "may", chosen as the trigger resolves.
#[test]
fn modular_counters_may_be_left_behind() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::counters_of,
        play::{bolt, choose, resolve_top},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, target::Target},
    };

    let mut s = five_color_setup(&["Arcbound Ravager", "Lightning Bolt"]);
    let dying = s.force_permanent_on_battlefield(0, "Arcbound Ravager");
    set_counters(&mut s, dying, CounterKind::PlusOnePlusOne, 1);
    let other = s.force_permanent_on_battlefield(0, "Arcbound Ravager");
    set_counters(&mut s, other, CounterKind::PlusOnePlusOne, 1);
    bolt(&mut s, dying);
    assert!(s.choose_target(Target::Permanent(other)));
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(counters_of(&s, other, CounterKind::PlusOnePlusOne), 1);
}

/// CR 603.3d: with no artifact creature the trigger has no target and leaves
/// the stack.
#[test]
fn modular_with_no_artifact_creature_does_nothing() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::counters_of,
        play::{bolt, settle},
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Arcbound Ravager", "Gray Ogre", "Lightning Bolt"]);
    let dying = s.force_permanent_on_battlefield(0, "Arcbound Ravager");
    set_counters(&mut s, dying, CounterKind::PlusOnePlusOne, 1);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    bolt(&mut s, dying);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
}

/// An animated Inkmoth Nexus is an artifact creature, and each death of a
/// Depot moves the counters it had that time.
#[test]
fn modular_moves_each_deaths_counters_to_an_animated_nexus() {
    use crate::support::{
        game::{animate, five_color_setup, move_card, set_counters},
        inspect::{card_of, counters_of, permanent_named},
        play::{activate, bolt, choose, pay_rest, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Power Depot", "Inkmoth Nexus", "Lightning Bolt"]);
    let nexus = s.force_permanent_on_battlefield(0, "Inkmoth Nexus");
    // Its own ability: that is what makes it an artifact creature.
    s.set_player_mana_pool(0, "1");
    activate(&mut s, nexus, 0);
    resolve_top(&mut s);
    let mut depot = s.force_permanent_on_battlefield(0, "Power Depot");
    let card = card_of(&s, depot);
    for (counters, total) in [(2, 2), (3, 5)] {
        animate(&mut s, depot);
        set_counters(&mut s, depot, CounterKind::PlusOnePlusOne, counters);
        bolt(&mut s, depot);
        assert!(s.choose_target(Target::Permanent(nexus)));
        resolve_top(&mut s);
        pay_rest(&mut s);
        settle(&mut s);
        assert_eq!(counters_of(&s, nexus, CounterKind::PlusOnePlusOne), total);
        if counters == 2 {
            // Back to hand and played again: a new object with its own counters.
            move_card(&mut s, card, ZoneType::Hand);
            s.game_mut().scenario_refresh_priority().unwrap();
            choose(&mut s, |a| matches!(a, Action::PlayLand { .. }));
            settle(&mut s);
            depot = permanent_named(&s, "Power Depot");
        }
    }
}

#[test]
fn prismatic_ending_exiles_a_permanent_up_to_the_colors_spent() {
    use crate::support::play::{cast_owned, choose_mode, settle, spend_colorless};
    let mut s = crate::support::game::five_color_setup(&[
        "Prismatic Ending",
        "Llanowar Elves",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    s.set_player_mana_pool(0, "W");
    cast_owned(&mut s, "Prismatic Ending");
    choose_mode(&mut s, 0);
    s.choose_target_named("Llanowar Elves");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Llanowar Elves")
        .is_empty());
}

/// The blockers offered at least one attacker when `attacker` attacks.
fn legal_blocks(
    s: &mut crate::support::game::Scenario,
    attacker: managym::state::game_object::PermanentId,
) -> Vec<(
    managym::state::game_object::PermanentId,
    Vec<managym::state::game_object::PermanentId>,
)> {
    let mut blocks = crate::support::cards::blocks_against(s, attacker);
    blocks.retain(|(_, offered)| !offered.is_empty());
    blocks
}

/// CR 702.28b: shadow blocks and is blocked only across shadow.
#[test]
fn cr_702_28b_shadow_creatures_block_and_are_blocked_only_by_shadow() {
    use crate::support::game::five_color_setup;

    let mut s = five_color_setup(&["Dauthi Voidwalker", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let shadow_attacker = s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    assert!(legal_blocks(&mut s.clone(), shadow_attacker).is_empty());

    let shadow_blocker = s.force_permanent_on_battlefield(1, "Dauthi Voidwalker");
    assert_eq!(
        legal_blocks(&mut s, shadow_attacker),
        [(shadow_blocker, vec![shadow_attacker])]
    );

    // A shadow creature can't block a creature without shadow.
    let mut s = five_color_setup(&["Dauthi Voidwalker", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Dauthi Voidwalker");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(legal_blocks(&mut s, attacker).is_empty());
    let _ = ogre;
}

/// CR 509.1b example: shadow plus flying needs a blocker with both.
#[test]
fn cr_509_1b_shadow_and_flying_need_a_blocker_with_both() {
    use crate::support::game::{five_color_setup, until_end_of_turn};
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };

    let mut s = five_color_setup(&["Dauthi Voidwalker"]);
    let attacker = s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    until_end_of_turn(
        &mut s,
        attacker,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
    let shadow = s.force_permanent_on_battlefield(1, "Dauthi Voidwalker");
    assert!(legal_blocks(&mut s.clone(), attacker).is_empty());
    until_end_of_turn(
        &mut s,
        shadow,
        Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
    );
    assert_eq!(legal_blocks(&mut s, attacker), [(shadow, vec![attacker])]);
}

/// CR 702.36b: fear is blocked only by artifact and/or black creatures.
#[test]
fn cr_702_36b_fear_is_blocked_only_by_black_or_artifact_creatures() {
    use crate::support::game::{five_color_setup, until_end_of_turn};
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };

    let mut s = five_color_setup(&["Gray Ogre", "Vile Entomber", "Bear Cub"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        attacker,
        Modification::AddKeywords(Keywords::of(&[Keyword::Fear])),
    );
    s.force_permanent_on_battlefield(1, "Bear Cub");
    assert!(legal_blocks(&mut s.clone(), attacker).is_empty());
    let black = s.force_permanent_on_battlefield(1, "Vile Entomber");
    assert_eq!(legal_blocks(&mut s, attacker), [(black, vec![attacker])]);
}

/// Dauthi Voidwalker exiles opponents' cards with void counters (never
/// tokens or its controller's cards), and any Voidwalker can play one free.
#[test]
fn dauthi_voidwalker_exiles_opponent_cards_with_void_counters_and_plays_one_free() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{activate, bolt, castable, settle},
    };
    use managym::state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Dauthi Voidwalker",
        "Gray Ogre",
        "Bear Cub",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    let mine = s.force_permanent_on_battlefield(0, "Bear Cub");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    bolt(&mut s, mine);
    settle(&mut s);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .len(),
        2,
        "own card (and the Bolt) go to the graveyard"
    );
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, theirs);
    settle(&mut s);
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .to_vec();
    let [exiled] = exile[..] else {
        panic!("expected the Ogre in exile, got {exile:?}");
    };
    assert_eq!(
        s.game().state.object_counters[&exiled].get(CounterKind::Void),
        1
    );
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(1))
        .is_empty());

    // A second Voidwalker plays the card; the marker lives on the card.
    let walker = s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    clear_summoning_sickness(&mut s, walker);
    assert!(!castable(&mut s, exiled));
    activate(&mut s, walker, 0);
    settle(&mut s);
    assert!(castable(&mut s, exiled));
}

/// Ruling 2021-06-18: tokens still die under Dauthi Voidwalker.
#[test]
fn dauthi_voidwalker_leaves_dying_tokens_to_cease_in_the_graveyard() {
    use crate::support::{
        game::five_color_setup,
        play::{bolt, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = five_color_setup(&["Dauthi Voidwalker", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    s.game_mut().create_token("token.bear_2_2_g", PlayerId(1));
    let bear = s.battlefield_permanents_named(1, "Bear Token")[0];
    bolt(&mut s, bear);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Bear Token").is_empty());
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .is_empty());
}

/// Ruling 2021-06-18: a card discarded by an opponent is exiled with a void
/// counter instead of reaching the graveyard (CR 614.6, 122.1).
#[test]
fn dauthi_voidwalker_exiles_cards_an_opponent_discards() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast, choose_mode, settle, spend_colorless, target_opponent},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_setup(&["Dauthi Voidwalker", "Mind Twist", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    for _ in 0..4 {
        force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    }
    cast(&mut s, "Mind Twist");
    choose_mode(&mut s, 1);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        target_opponent(&mut s);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .to_vec();
    assert_eq!(exile.len(), 1);
    assert_eq!(
        s.game().state.object_counters[&exile[0]].get(CounterKind::Void),
        1
    );
    // The exiled card was still discarded (CR 701.9c), so discard triggers see it.
    assert_eq!(s.game().state.turn.history[1].cards_discarded, 1);
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(1))
        .is_empty());
}

/// Rulings 2021-06-18: playing an exiled card still follows normal timing
/// (CR 601.3) and still requires its additional costs (CR 601.2b, 118.9d).
#[test]
fn dauthi_voidwalker_play_permission_keeps_timing_and_additional_costs() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        play::{activate, cast, castable, choose_mode, settle, spend_colorless, target_opponent},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Dauthi Voidwalker",
        "Mind Twist",
        "Thrill of Possibility",
        "Gray Ogre",
        "Lightning Bolt",
        "Lightning Bolt",
    ]);
    let walker = s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    clear_summoning_sickness(&mut s, walker);
    force_new_card_in_hand(&mut s, 1, "Thrill of Possibility");
    cast(&mut s, "Mind Twist");
    choose_mode(&mut s, 1);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        target_opponent(&mut s);
    }
    spend_colorless(&mut s);
    settle(&mut s);
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .to_vec();
    let [thrill] = exile[..] else {
        panic!("expected Thrill in exile, got {exile:?}");
    };
    activate(&mut s, walker, 0);
    settle(&mut s);

    // The additional discard cost is still owed; with no card to discard the
    // free cast is unavailable.
    assert!(!castable(&mut s, thrill));
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(castable(&mut s, thrill));
}

/// Ruling 2021-06-18: a card played through Dauthi Voidwalker keeps its
/// normal timing (CR 601.3).
#[test]
fn dauthi_voidwalker_play_permission_keeps_sorcery_timing() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{activate, bolt, castable, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = five_color_setup(&["Dauthi Voidwalker", "Gray Ogre", "Lightning Bolt"]);
    let walker = s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    clear_summoning_sickness(&mut s, walker);
    let their_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, their_ogre);
    settle(&mut s);
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .to_vec();
    let [ogre] = exile[..] else {
        panic!("expected the Ogre in exile, got {exile:?}");
    };
    activate(&mut s, walker, 0);
    settle(&mut s);
    assert!(castable(&mut s, ogre));
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, other);
    assert!(
        !castable(&mut s, ogre),
        "a spell on the stack blocks sorcery-speed casting"
    );
}

/// XMage #13089: Dauthi Voidwalker's replacement functions only on the
/// battlefield; in hand an opponent's dying creature reaches the graveyard.
#[test]
fn dauthi_voidwalker_in_hand_does_not_exile_opponent_cards() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{bolt, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = five_color_setup(&["Dauthi Voidwalker", "Gray Ogre", "Lightning Bolt"]);
    force_new_card_in_hand(&mut s, 0, "Dauthi Voidwalker");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    bolt(&mut s, theirs);
    settle(&mut s);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(1))
            .len(),
        1
    );
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .is_empty());
}

/// XMage `test_FromStack`: an opponent's resolving instant is exiled with a
/// void counter instead of reaching the graveyard (CR 614.6, 122.1).
#[test]
fn dauthi_voidwalker_exiles_an_opponents_resolving_spell() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast, cast_card, settle, target_opponent},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Dauthi Voidwalker", "Lightning Bolt", "Mountain"]);
    s.force_permanent_on_battlefield(0, "Dauthi Voidwalker");
    s.force_permanent_on_battlefield(0, "Mountain");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    s.pass_priority();
    s.force_permanent_on_battlefield(1, "Mountain");
    let theirs = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, theirs);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .to_vec();
    let [exiled] = exile[..] else {
        panic!("expected their Bolt in exile, got {exile:?}");
    };
    assert_eq!(
        s.game().state.object_counters[&exiled].get(CounterKind::Void),
        1
    );
    // Our own Bolt still goes to our graveyard.
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .len(),
        1
    );
}

use crate::support::{
    game::{five_color_setup, force_new_card_in_hand, Scenario},
    inspect::zone_of,
    play::{attack_with, cast_card, choose, resolve_everything, spend_colorless},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{game_object::ObjectId, zone::ZoneType},
};

const RAGAVAN: &str = "Ragavan, Nimble Pilferer";

/// Cast Ragavan in the first main phase, dashing it or not.
fn cast_ragavan(s: &mut Scenario, dash: bool) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, RAGAVAN);
    s.advance_to_active_step(0, StepKind::Main);
    cast_card(s, card);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::PayOrNot,
        "dash is offered"
    );
    choose(s, |a| {
        if dash {
            matches!(a, Action::PayCost { .. })
        } else {
            matches!(a, Action::Decline { .. })
        }
    });
    spend_colorless(s);
    resolve_everything(s);
    card
}

/// CR 702.109a: the dashed creature has haste, so it attacks the turn it is
/// cast; the Treasure and exiled card come from its combat damage.
#[test]
fn dashed_ragavan_attacks_immediately_and_steals_the_top_card() {
    let mut s = five_color_setup(&[RAGAVAN, "Gray Ogre"]);
    let card = cast_ragavan(&mut s, true);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    let top = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, managym::state::game_object::PlayerId(1))
        .last()
        .copied();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ragavan);
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    assert_eq!(zone_of(&s, top.unwrap()), Some(ZoneType::Exile));
    let _ = card;
}

/// CR 702.109a: the dashed creature returns at the beginning of the next
/// end step.
#[test]
fn dashed_ragavan_returns_to_hand_at_the_end_step() {
    let mut s = five_color_setup(&[RAGAVAN]);
    let card = cast_ragavan(&mut s, true);
    assert_eq!(s.battlefield_permanents_named(0, RAGAVAN).len(), 1);
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert!(s.battlefield_permanents_named(0, RAGAVAN).is_empty());
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

/// CR 702.109a: the return is a delayed trigger created on resolution, so
/// losing all abilities before the end step doesn't stop it.
#[test]
fn dashed_ragavan_that_lost_all_abilities_still_returns() {
    let mut s = five_color_setup(&[RAGAVAN]);
    let card = cast_ragavan(&mut s, true);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    crate::support::game::until_end_of_turn(
        &mut s,
        ragavan,
        managym::state::effect::Modification::LoseAllAbilities,
    );
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

/// Ruling 2021-06-18: a creature that left the battlefield before the end
/// step doesn't return.
#[test]
fn dashed_ragavan_that_died_stays_in_the_graveyard() {
    let mut s = five_color_setup(&[RAGAVAN, "Lightning Bolt"]);
    let card = cast_ragavan(&mut s, true);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    crate::support::play::bolt(&mut s, ragavan);
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Ruling 2021-06-18: a Clone copying a dashed Ragavan isn't dashed
/// itself, so it stays on the battlefield at the end step.
#[test]
fn a_copy_of_a_dashed_ragavan_is_not_dashed() {
    let mut s = five_color_setup(&[RAGAVAN, "Clone"]);
    let card = cast_ragavan(&mut s, true);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    let clone = force_new_card_in_hand(&mut s, 0, "Clone");
    cast_card(&mut s, clone);
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ragavan)));
    // The copy is legendary too (CR 704.5j): keep the copy, so the dash
    // return trigger's object is gone and nothing returns the copy.
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    let copy = crate::support::inspect::permanent_of(&s, clone).unwrap();
    let copy_object = crate::support::inspect::card_of(&s, copy);
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::SelectCard { object, .. } if *object == copy_object))
        .unwrap();
    s.step_action(index);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Battlefield));
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Battlefield));
}

/// Dash Ragavan into an undefended opponent with `top` pinned on their
/// library; returns the exiled card and the second main phase scenario.
fn steal_with_ragavan(top: &str) -> Scenario {
    let mut s = five_color_setup(&[RAGAVAN, "Gray Ogre", "Mountain"]);
    crate::support::game::pin_library_top(&mut s, 1, &[top]);
    cast_ragavan(&mut s, true);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ragavan);
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s
}

/// Whether any offered cast takes a card out of exile.
fn cast_offered_from_exile(s: &Scenario) -> bool {
    s.action_space().actions.iter().any(|a| {
        matches!(a, Action::CastSpell { object, .. }
            if zone_of(s, *object) == Some(ZoneType::Exile))
    })
}

/// Ruling 2021-06-18: the exiled card is cast with all costs paid and at
/// ordinary timing (a creature only in a main phase, never at the end step).
#[test]
fn the_exiled_card_can_be_cast_with_its_mana_cost() {
    let mut s = steal_with_ragavan("Gray Ogre");
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !cast_offered_from_exile(&s),
        "the exiled card still costs its mana cost"
    );
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(cast_offered_from_exile(&s));
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !cast_offered_from_exile(&s),
        "a creature keeps sorcery timing"
    );
}

/// Ruling 2021-06-18: the Treasure is created even when the defending
/// player has no card left to exile.
#[test]
fn ragavan_creates_a_treasure_when_the_library_is_empty() {
    let mut s = five_color_setup(&[RAGAVAN, "Gray Ogre"]);
    crate::support::game::shorten_library(&mut s, 1, 0);
    cast_ragavan(&mut s, true);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ragavan);
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Ruling 2021-06-18: paying the dash cost is still casting a spell, so it
/// can be countered and then never reaches the battlefield.
#[test]
fn a_dashed_ragavan_is_still_cast_as_a_spell_and_can_be_countered() {
    use crate::support::cards::counter_pending_spell;
    let mut s = five_color_setup(&[RAGAVAN, "Counterspell"]);
    let card = force_new_card_in_hand(&mut s, 0, RAGAVAN);
    s.advance_to_active_step(0, StepKind::Main);
    cast_card(&mut s, card);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    counter_pending_spell(&mut s, card, 1);
    assert!(s.battlefield_permanents_named(0, RAGAVAN).is_empty());
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Ruling 2021-06-18: a land exiled this way can't be played.
#[test]
fn an_exiled_land_cannot_be_played() {
    let s = steal_with_ragavan("Mountain");
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if zone_of(&s, *object) == Some(ZoneType::Exile))));
}

/// The permission lasts until end of turn only.
#[test]
fn the_exiled_card_cannot_be_cast_next_turn() {
    let mut s = steal_with_ragavan("Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!cast_offered_from_exile(&s));
}

/// Casting for {R} neither grants haste nor returns it.
#[test]
fn normally_cast_ragavan_is_summoning_sick_and_stays() {
    let mut s = five_color_setup(&[RAGAVAN]);
    cast_ragavan(&mut s, false);
    let ragavan = s.battlefield_permanents_named(0, RAGAVAN)[0];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::DeclareAttacker { permanent, .. } if *permanent == ragavan)));
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, RAGAVAN).len(), 1);
}
