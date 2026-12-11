//! Tests for cards filed in `src/roe.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::zone_of;
use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, force_new_card_in_hand, move_to_hand, Scenario,
    },
    inspect::{
        can_activate, can_cast, counters_of, current_object, keywords, library_card, now,
        permanent, permanent_named,
    },
    play::{
        activate, activate_named, bolt, cast, cast_card, choose, choose_mode, enter_and_settle,
        resolve_top, settle, spend_colorless, spend_named,
    },
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        card::{Keyword, StaticAbility},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::{Mana, ManaRestriction},
        permanent::CounterKind,
        stack_object::StackObject,
        zone::ZoneType,
    },
};
use std::collections::BTreeMap;

#[test]
fn prism_consumes_generic_before_adding_chosen_color() {
    let mut s = five_color_setup(&["Prophetic Prism"]);
    s.allow_priority_floats();
    enter_and_settle(&mut s, "Prophetic Prism");
    s.set_player_mana_pool(0, "1");
    activate_named(&mut s, "Prophetic Prism", 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("U"));
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn prism_payment_preserves_the_spells_required_green_mana() {
    for lands in [
        ["Forest", "Island", "Island", "Mountain"],
        ["Island", "Island", "Mountain", "Forest"],
    ] {
        let mut s = five_color_setup(&["Prophetic Prism", "Gnarled Professor"]);
        for land in lands {
            enter_and_settle(&mut s, land);
        }
        enter_and_settle(&mut s, "Prophetic Prism");
        s.set_player_mana_pool(0, "0");
        cast(&mut s, "Gnarled Professor");
        activate_named(&mut s, "Prophetic Prism", 0);
        assert!(
            !s.game().state.permanents[permanent_named(&s, "Forest")]
                .as_ref()
                .unwrap()
                .tapped
        );
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        // Green is the only output that leaves the announced GG spell payable.
        assert_eq!(s.action_space().actions.len(), 1);
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        assert!(s.game().state.stack_objects.iter().any(|object| matches!(
            object,
            managym::state::stack_object::StackObject::Spell(spell)
                if s.game().state[spell.object].name == "Gnarled Professor"
        )));
    }
}

#[test]
fn prism_payment_preserves_required_blue_already_in_the_pool() {
    let mut s = five_color_setup(&["Prophetic Prism", "Gnarled Professor", "Counterspell"]);
    enter_and_settle(&mut s, "Forest");
    enter_and_settle(&mut s, "Prophetic Prism");
    s.set_player_mana_pool(0, "2GG");
    let professor = cast(&mut s, "Gnarled Professor");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Counterspell");
    let professor = now(&s, professor);
    choose(&mut s, |a| {
        matches!(a, Action::ChooseTarget {
        target: managym::state::game_object::Target::StackSpell(id), ..
    } if *id == professor)
    });
    activate_named(&mut s, "Prophetic Prism", 0);
    // Spend the Forest's G on Prism, retaining the pooled U for Counterspell.
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("U"));
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(s.game().state.stack_objects.len(), 2);
}

/// CR 605.3a/b, 118.3: one Treasure can pay Prism's activation cost;
/// sacrifice precedes the chosen-color output, and neither uses the stack.
#[test]
fn audit_prism_treasure_empty_pool_activation() {
    let deck = BTreeMap::from([
        ("Mountain".to_string(), 8),
        ("Prophetic Prism".to_string(), 1),
    ]);
    let mut s = Scenario::new(deck.clone(), deck, 177_605);
    s.allow_priority_floats();
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    // Only the activation is under test; do not introduce Prism's ETB draw.
    s.force_permanent_on_battlefield(0, "Prophetic Prism");
    s.game_mut().create_token("token.treasure", PlayerId(0));
    s.set_player_mana_pool(0, "0");
    activate_named(&mut s, "Prophetic Prism", 0);
    // Paying the upfront cost exposes the nested Treasure/color decisions.
    activate_named(&mut s, "Treasure Token", 0);
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 4, .. })
    });
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("U"));
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    assert!(
        s.game().state.permanents[permanent_named(&s, "Prophetic Prism")]
            .as_ref()
            .unwrap()
            .tapped
    );
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn priority_prism_activation_can_use_a_treasure_for_its_upfront_cost() {
    let mut s = five_color_setup(&["Prophetic Prism", "Tireless Provisioner"]);
    s.allow_priority_floats();
    enter_and_settle(&mut s, "Prophetic Prism");
    s.game_mut().create_token("token.treasure", PlayerId(0));
    s.set_player_mana_pool(0, "0");
    s.game_mut().scenario_refresh_priority().unwrap();
    let prism = permanent_named(&s, "Prophetic Prism");
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == prism))
        .expect("Prism is offered when Treasure can fund its upfront cost");
    s.step_action(index);
}

#[test]
fn prism_upfront_payment_preserves_professors_second_green() {
    for sources in [
        ["Forest", "Island", "Prophetic Prism", "Island", "Mountain"],
        ["Mountain", "Island", "Prophetic Prism", "Island", "Forest"],
    ] {
        let mut s = five_color_setup(&["Prophetic Prism", "Gnarled Professor"]);
        for name in sources {
            enter_and_settle(&mut s, name);
        }
        s.set_player_mana_pool(0, "0");
        let professor = cast(&mut s, "Gnarled Professor");
        assert!(s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::ActivateAbility { .. })));
        activate_named(&mut s, "Prophetic Prism", 0);
        assert!(
            !s.game().state.permanents[permanent_named(&s, "Forest")]
                .as_ref()
                .unwrap()
                .tapped
        );
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        assert_eq!(s.action_space().actions.len(), 1);
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
        assert_eq!(zone_of(&s, professor), Some(ZoneType::Stack));
        settle(&mut s);
        assert!(!s
            .battlefield_permanents_named(0, "Gnarled Professor")
            .is_empty());
    }
}

#[test]
fn prism_payment_offers_execute_and_restore_without_mutating_sibling_forks() {
    use managym::{search_state::witness, Game};

    fn complete_every_offer(game: &mut Game, spell: ObjectId, depth: usize) {
        if game
            .state
            .card_id(spell)
            .map(|card| game.state.object_of(card))
            .and_then(|object| game.state.zones.zone_of(object))
            == Some(ZoneType::Stack)
        {
            return;
        }
        assert!(
            depth > 0,
            "payment must complete within its mana-ability and fixed-source decisions"
        );
        let root = witness(game);
        let actions = game.action_space().unwrap().actions.clone();
        assert!(!actions.is_empty());
        for action_index in 0..actions.len() {
            let mark = game.clone();
            game.step(action_index).unwrap();
            complete_every_offer(game, spell, depth - 1);
            *game = mark;
            assert_eq!(witness(game), root);
        }
    }

    for forests in 0..=2 {
        let mut s = five_color_setup(&["Prophetic Prism", "Gnarled Professor"]);
        for _ in 0..forests {
            enter_and_settle(&mut s, "Forest");
        }
        for name in ["Island", "Prophetic Prism", "Island", "Mountain"] {
            enter_and_settle(&mut s, name);
        }
        s.set_player_mana_pool(0, "0");
        let professor = library_card(&s, 0, "Gnarled Professor");
        let professor = move_card(&mut s, professor, ZoneType::Hand);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, professor), forests > 0);
        if forests == 0 {
            continue;
        }
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == professor),
        );
        let root = witness(s.game());
        let mut branch = s.game().clone();
        // Three original mana-ability decisions plus at most one tap per land.
        complete_every_offer(&mut branch, professor, 3 + forests + 3);
        assert_eq!(witness(s.game()), root);
        assert_eq!(witness(&branch), root);
    }
}

#[test]
fn prism_upfront_payment_can_preserve_mana_already_in_the_pool() {
    let mut s = five_color_setup(&["Prophetic Prism", "Gnarled Professor"]);
    for name in ["Prophetic Prism", "Island", "Island", "Mountain"] {
        enter_and_settle(&mut s, name);
    }
    s.set_player_mana_pool(0, "G");
    let professor = cast(&mut s, "Gnarled Professor");
    activate_named(&mut s, "Prophetic Prism", 0);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(zone_of(&s, professor), Some(ZoneType::Stack));
}

#[test]
fn prism_upfront_payment_search_preserves_a_required_pooled_white() {
    let mut s = five_color_setup(&["Prophetic Prism", "Serra Angel"]);
    enter_and_settle(&mut s, "Prophetic Prism");
    s.set_player_mana_pool(0, "WUUUU");
    let angel = cast(&mut s, "Serra Angel");
    activate_named(&mut s, "Prophetic Prism", 0);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("WUUU"));
    assert_eq!(s.action_space().actions.len(), 1);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert_eq!(zone_of(&s, angel), Some(ZoneType::Stack));
}

// Exhaustive tiny-board proof: expected accounting below is printed-cost
// arithmetic, not a second call to the feasibility model.
#[test]
fn nested_mana_every_offer_completes_replays_and_rolls_back() {
    use managym::{search_state::witness, state::game_object::PermanentId, Game};

    struct Expected {
        spell: Option<ObjectId>,
        prism: PermanentId,
        treasure: PermanentId,
    }

    fn explore(
        game: &mut Game,
        root: &Game,
        expected: &Expected,
        prefix: &mut Vec<usize>,
        nodes: &mut usize,
    ) {
        *nodes += 1;
        assert!(*nodes <= 256, "tiny board node bound");
        assert!(prefix.len() <= 8, "one Treasure, one filter, one spell");
        // The spell is on the stack from its announcement (CR 601.2a); it
        // is complete once cast (CR 601.2i).
        let complete = if expected.spell.is_some() {
            !game.state.turn.casts.this_turn[0].is_empty()
        } else {
            game.state.suspended_decision.is_none()
        };
        if complete {
            // Treasure contributes exactly one; Prism spends one then adds one.
            // Goblin spends the remaining R. Mana abilities add no stack object.
            assert!(game.state.permanents[expected.treasure].is_none());
            let prism_tapped = game.state.permanents[expected.prism]
                .as_ref()
                .unwrap()
                .tapped;
            assert_eq!(
                game.state.players[0].mana_pool.total(),
                u16::from(expected.spell.is_none())
            );
            assert_eq!(
                game.state.stack_objects.len(),
                usize::from(expected.spell.is_some())
            );
            if expected.spell.is_none() {
                assert!(prism_tapped);
            }
            let mut replay = root.clone();
            for action_index in prefix.iter().copied() {
                replay.step(action_index).unwrap();
            }
            assert_eq!(
                witness(&replay),
                witness(game),
                "complete Command prefix replay"
            );
            return;
        }
        let before = witness(game);
        let actions = game.action_space().unwrap().actions.clone();
        assert!(
            !actions.is_empty(),
            "an offered transition must have a continuation"
        );
        for action_index in 0..actions.len() {
            let mark = game.clone();
            game.step(action_index).unwrap();
            prefix.push(action_index);
            explore(game, root, expected, prefix, nodes);
            prefix.pop();
            *game = mark;
            assert_eq!(
                witness(game),
                before,
                "exact pools, objects, queues, RNG and offers"
            );
        }
    }

    for spell in [false, true] {
        let mut s = five_color_setup(&["Prophetic Prism", "Tireless Provisioner", "Raging Goblin"]);
        s.allow_priority_floats();
        enter_and_settle(&mut s, "Prophetic Prism");
        s.game_mut().create_token("token.treasure", PlayerId(0));
        let prism = permanent_named(&s, "Prophetic Prism");
        let treasure = permanent_named(&s, "Treasure Token");
        s.set_player_mana_pool(0, "0");
        s.game_mut().scenario_refresh_priority().unwrap();
        let spell = if spell {
            Some(cast(&mut s, "Raging Goblin"))
        } else {
            activate_named(&mut s, "Prophetic Prism", 0);
            // The upfront cost precedes both tap and output.
            assert!(!s.game().state.permanents[prism].as_ref().unwrap().tapped);
            assert!(s.game().state.permanents[treasure].is_some());
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
            None
        };
        let root = s.game().clone();
        let original = witness(&root);
        let mut branch = root.clone();
        let mut nodes = 0;
        explore(
            &mut branch,
            &root,
            &Expected {
                spell,
                prism,
                treasure,
            },
            &mut Vec::new(),
            &mut nodes,
        );
        assert!(nodes >= 10, "visible color alternatives were explored");
        assert_eq!(witness(&root), original, "sibling isolation");
    }
}

#[test]
fn filters_require_a_real_seed_and_do_not_reuse_a_reserved_source() {
    for seed in [false, true] {
        let mut s = five_color_setup(&["Prophetic Prism", "Tireless Provisioner"]);
        s.allow_priority_floats();
        // Use two distinct printed copies; identical output does not make
        // their tap and sacrifice identities interchangeable.
        enter_and_settle(&mut s, "Prophetic Prism");
        enter_and_settle(&mut s, "Prophetic Prism");
        if seed {
            s.game_mut().create_token("token.treasure", PlayerId(0));
        }
        s.set_player_mana_pool(0, "0");
        s.game_mut().scenario_refresh_priority().unwrap();
        let filters: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ActivateAbility { permanent, .. }
                    if s.game().state[s.game().state.permanents[*permanent]
                        .as_ref()
                        .unwrap()
                        .object]
                        .name
                        == "Prophetic Prism" =>
                {
                    Some(*permanent)
                }
                _ => None,
            })
            .collect();
        assert_eq!(filters.len(), if seed { 1 } else { 0 });
        if seed {
            assert_eq!(
                s.game()
                    .action_aliases()
                    .iter()
                    .filter(|&&(_, alias)| s.game().state[alias].name == "Prophetic Prism")
                    .count(),
                1
            );
            choose(
                &mut s,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == filters[0]),
            );
            // The unpaid filter is reserved, and the other seedless filter
            // cannot spend Treasure and leave the original payment unpaid.
            let actions = &s.action_space().actions;
            assert!(!actions.iter().any(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == filters[0])));
            activate_named(&mut s, "Treasure Token", 0);
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
            assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
            assert!(s.game().state.stack_objects.is_empty());
        }
    }
}

#[test]
fn prism_pool_alternatives_keep_restrictions_and_expiring_mana_classes() {
    for blue in [2, 3] {
        let mut s = five_color_setup(&["Prophetic Prism", "Serra Angel"]);
        enter_and_settle(&mut s, "Prophetic Prism");
        s.set_player_mana_pool(0, &format!("W{}", "U".repeat(blue)));
        s.game_mut().state.players[0].mana_pool.add(
            &Mana::parse("U").with_expiry(managym::state::mana::ManaExpiry::EndOfCombat),
            None,
        );
        let angel = library_card(&s, 0, "Serra Angel");
        let angel = move_card(&mut s, angel, ZoneType::Hand);
        s.game_mut().scenario_refresh_priority().unwrap();
        // Five total mana is necessary: the filter conserves total mana.
        assert_eq!(can_cast(&s, angel), blue == 3);
        if blue == 3 {
            choose(
                &mut s,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == angel),
            );
            activate_named(&mut s, "Prophetic Prism", 0);
            crate::support::inspect::assert_choice_contract(&s);
            spend_named(&mut s, |label| label.contains("end of combat"));
            assert_eq!(
                s.game().state.players[0]
                    .mana_pool
                    .expiry_total(managym::state::mana::ManaExpiry::EndOfCombat),
                0
            );
            assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("WUUU"));
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
            // The nested filter paid once: the Angel's receipt holds its five
            // units, names the Prism for the one it made, and never counts
            // the unit the Prism's own fee consumed.
            let spent = s
                .game()
                .state
                .stack_objects
                .iter()
                .find_map(|object| match object {
                    managym::state::stack_object::StackObject::Spell(spell) => {
                        Some(spell.spent.clone())
                    }
                    _ => None,
                })
                .expect("the Angel is on the stack");
            assert_eq!(spent.total(), 5);
            let sources = spent.mana_sources();
            assert_eq!(sources.len(), 1);
            assert_eq!(s.game().state[sources[0].object].name, "Prophetic Prism");
            let from_prism = spent.mana().iter().filter(|unit| unit.source.is_some());
            assert_eq!(from_prism.count(), 1);
        }
    }
}

#[test]
fn filtering_cannot_launder_restricted_mana_from_a_mixed_pool() {
    for unrestricted in [false, true] {
        let mut s = five_color_setup(&["Prophetic Prism"]);
        s.allow_priority_floats();
        enter_and_settle(&mut s, "Prophetic Prism");
        s.set_player_mana_pool(0, if unrestricted { "U" } else { "0" });
        let lesson = ManaRestriction::spell(["Lesson"]);
        let restricted = Mana::restricted_to(lesson, [0, 1, 0, 0, 0, 0]);
        s.game_mut().state.players[0]
            .mana_pool
            .add(&restricted, None);
        s.game_mut().scenario_refresh_priority().unwrap();
        let prism = permanent_named(&s, "Prophetic Prism");
        assert_eq!(s.action_space().actions.iter().any(|action|
            matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == prism)
        ), unrestricted);
        if unrestricted {
            activate_named(&mut s, "Prophetic Prism", 0);
            assert_eq!(s.game().state.players[0].mana_pool.mana[1], 0);
            assert_eq!(
                s.game().state.players[0].mana_pool.classes(),
                restricted.classes()
            );
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
            assert_eq!(s.game().state.players[0].mana_pool.mana[4], 1);
            assert_eq!(
                s.game().state.players[0].mana_pool.classes(),
                restricted.classes()
            );
        }
    }
}

#[test]
fn nested_mana_nonmana_life_cost_is_reserved_and_paid_once() {
    for life in [1, 3] {
        let mut s = five_color_setup(&["Prophetic Prism", "Tireless Provisioner"]);
        s.allow_priority_floats();
        enter_and_settle(&mut s, "Prophetic Prism");
        s.game_mut().create_token("token.treasure", PlayerId(0));
        let treasure = permanent_named(&s, "Treasure Token");
        let source_object = s.game().state.permanents[treasure].as_ref().unwrap().object;
        s.game_mut().state[source_object].activated_abilities[0]
            .costs
            .push(managym::state::ability::PaymentCost::Life(2));
        s.game_mut().state.players[0].life = life;
        s.set_player_mana_pool(0, "0");
        s.game_mut().scenario_refresh_priority().unwrap();
        let prism = permanent_named(&s, "Prophetic Prism");
        assert_eq!(
            s.action_space().actions.iter().any(
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == prism)
            ),
            life >= 2
        );
        if life >= 2 {
            activate_named(&mut s, "Prophetic Prism", 0);
            activate_named(&mut s, "Treasure Token", 0);
            assert_eq!(s.game().state.players[0].life, 1);
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
            assert_eq!(s.game().state.players[0].life, 1);
            assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
        }
    }
}

/// A creature's {6} waterbend ability costs {4}; June's {1} stays {1}; an
/// artifact's ability and an opponent's creature are unaffected.
#[test]
fn training_grounds_reduces_creature_activations_to_no_less_than_one_mana() {
    let mut s = five_color_setup(&[
        "Training Grounds",
        "Katara, Bending Prodigy",
        "June, Bounty Hunter",
        "Prophetic Prism",
    ]);
    let katara = s.force_permanent_on_battlefield(0, "Katara, Bending Prodigy");
    let june = s.force_permanent_on_battlefield(0, "June, Bounty Hunter");
    let prism = s.force_permanent_on_battlefield(0, "Prophetic Prism");
    let rival = s.force_permanent_on_battlefield(1, "Katara, Bending Prodigy");
    let cost = |s: &Scenario, id| {
        s.game().characteristics(id).activated_abilities[0]
            .mana_cost
            .clone()
    };
    let before = [katara, june, prism, rival].map(|id| cost(&s, id));
    s.force_permanent_on_battlefield(0, "Training Grounds");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(cost(&s, katara).generic(), before[0].generic() - 2);
    assert_eq!(cost(&s, june), before[1]);
    assert_eq!(cost(&s, june).mana_value, 1);
    assert_eq!(cost(&s, prism), before[2]);
    assert_eq!(cost(&s, rival), before[3]);
}

#[test]
fn prism_upfront_pools_the_whole_fee_before_spending_any_unit() {
    let mut s = five_color_setup(&["Prophetic Prism"]);
    s.allow_priority_floats();
    enter_and_settle(&mut s, "Prophetic Prism");
    enter_and_settle(&mut s, "Forest");
    let prism = permanent_named(&s, "Prophetic Prism");
    let card = s.game().state.permanents[prism].as_ref().unwrap().object;
    // A two-mana filter fee distinguishes full-cost production from a
    // witness that spends one pooled unit before producing the rest.
    s.game_mut().state[card].activated_abilities[0].mana_cost =
        managym::state::mana::ManaCost::parse("2");
    s.set_player_mana_pool(0, "U");
    activate_named(&mut s, "Prophetic Prism", 0);
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 4, .. })
    });
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
}

/// Evolving Wilds is sacrificed as the ability is activated and fetches one
/// basic land, which enters tapped; a nonbasic land is not offered.
#[test]
fn evolving_wilds_sacrifices_itself_for_a_tapped_basic_land() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, has_action, library_card, tapped, zone_of},
        play::{activate, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&["Evolving Wilds", "Rumble Arena"]);
    let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let wilds_card = card_of(&s, wilds);
    activate(&mut s, wilds, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(zone_of(&s, wilds_card), Some(ZoneType::Graveyard));
    let forest = library_card(&s, 0, "Forest");
    let arena = library_card(&s, 0, "Rumble Arena");
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == arena)
    ));
    select_card(&mut s, forest);
    settle(&mut s);
    let [entered] = s.battlefield_permanents_named(0, "Forest")[..] else {
        panic!("one Forest entered")
    };
    assert!(tapped(&s, entered));
}

#[test]
fn foundations_5d_battle_rattle_shaman() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{choose_mode, pass_until, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;
    use managym::state::game_object::{PlayerId, Target};

    let mut s = five_color_setup(&["Battle-Rattle Shaman", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Battle-Rattle Shaman");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::ChooseTarget,
        "beginning of combat trigger".into(),
    );
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(crate::support::inspect::mode_labels(&s)[0].contains("+2/+0"));
    for (mode, power) in [(0, 4), (1, 2)] {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        settle(&mut branch);
        assert_eq!(branch.game().characteristics(ogre).power, power);
        branch.advance_to_active_step(1, StepKind::Main);
        assert_eq!(branch.game().characteristics(ogre).power, 2);
    }
}

#[test]
fn foundations_5e_fleeting_distraction() {
    crate::assert_targeted_pump("Fleeting Distraction", "Gray Ogre", 1, (1, 2), &[], 0, 1);
}

#[test]
fn foundations_5f_pelakka_wurm() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{enter_and_settle, move_and_settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Pelakka Wurm"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    let wurm = enter_and_settle(&mut s, "Pelakka Wurm");
    s.assert_life(0, 27);
    s.assert_zone_size(0, ZoneType::Hand, hand);
    move_and_settle(&mut s, wurm, ZoneType::Graveyard);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    s.assert_life(0, 27);
}

/// "{8}: Target creature gets +5/+5 and gains trample until end of turn."
#[test]
fn foundations_5f_wildheart_invoker() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };
    let mut s = five_color_setup(&["Wildheart Invoker", "Gray Ogre"]);
    let invoker = s.force_permanent_on_battlefield(0, "Wildheart Invoker");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "8");
    activate(&mut s, invoker, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 7));
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
}

#[test]
fn cr_707_5_clone_triggers_wall_of_omens_on_entry() {
    use crate::support::{game::five_color_setup, inspect::permanent_of, play::cast_clone_as};
    use managym::state::{card::Keyword, zone::ZoneType};

    let mut s = five_color_setup(&["Wall of Omens", "Clone"]);
    let wall = s.force_permanent_on_battlefield(1, "Wall of Omens");
    let hand = s.zone_size(0, ZoneType::Hand);
    let clone = cast_clone_as(&mut s, wall);
    let copy = s.game().characteristics(permanent_of(&s, clone).unwrap());
    assert_eq!(copy.name, "Wall of Omens");
    assert!(copy.keywords.has(Keyword::Defender));
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

fn twin_setup() -> Scenario {
    five_color_setup(&[
        "Splinter Twin",
        "Gray Ogre",
        "Consign to Memory",
        "Flesh Duplicate",
    ])
}

/// Cast Splinter Twin from player 0's hand onto `creature`.
fn enchant_twin(s: &mut Scenario, creature: PermanentId) -> ObjectId {
    let twin = cast(s, "Splinter Twin");
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(s);
    let aura = crate::support::inspect::permanent_of(s, twin).unwrap();
    let enchanted = permanent(s, creature).object;
    assert_eq!(permanent(s, aura).attached_object(), Some(enchanted));
    twin
}

/// Player 0's tokens named `name`.
fn twin_tokens(s: &Scenario, name: &str) -> Vec<PermanentId> {
    s.battlefield_permanents_named(0, name)
        .into_iter()
        .filter(|&id| !s.game().state[permanent(s, id).object].is_card())
        .collect()
}

/// The enchanted creature taps to make a hasty token copy of itself
/// (CR 707.9b exception), which lacks the granted ability (CR 707.2: the
/// Aura's grant is not a copiable value) and is exiled at the beginning
/// of the next end step.
#[test]
fn twin_copies_the_enchanted_creature_until_the_next_end_step() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::{card_of, tapped},
    };
    use managym::state::{card::CardType, effect::Modification, mana::Color};
    let mut s = five_color_setup(&["Splinter Twin", "Gray Ogre", "Pacifism"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    enchant_twin(&mut s, ogre);
    let pacifism = cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddTypes(vec![CardType::Artifact]),
    );
    until_end_of_turn(&mut s, ogre, Modification::SetColors([Color::Blue].into()));
    until_end_of_turn(&mut s, ogre, Modification::pump(3, 3));
    activate(&mut s, ogre, 0);
    settle(&mut s);
    assert!(permanent(&s, ogre).tapped);
    let token = twin_tokens(&s, "Gray Ogre");
    assert_eq!(token.len(), 1);
    let view = s.game().characteristics(token[0]);
    assert!(keywords(&s, token[0]).has(Keyword::Haste));
    assert_eq!(view.pt(), (2, 2));
    assert!(!view.types.is_artifact());
    assert_eq!(view.colors, [Color::Red].into());
    assert_eq!(counters_of(&s, token[0], CounterKind::PlusOnePlusOne), 0);
    assert!(!tapped(&s, token[0]));
    assert!(view.activated_abilities.is_empty());
    let pacifism = crate::support::inspect::permanent_of(&s, pacifism).unwrap();
    assert_eq!(
        permanent(&s, pacifism).attached_object(),
        Some(card_of(&s, ogre))
    );

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(twin_tokens(&s, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), vec![ogre]);
}

/// CR 113.7a, 707.4: the ability uses the dead Clone's last copiable values.
#[test]
fn splinter_twin_copies_a_creature_killed_in_response() {
    use crate::support::{inspect::permanent_of, play::cast_clone_as};

    let mut s = five_color_setup(&["Splinter Twin", "Runeclaw Bear", "Clone", "Lightning Bolt"]);
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let clone = cast_clone_as(&mut s, bear);
    let copy = permanent_of(&s, clone).unwrap();
    clear_summoning_sickness(&mut s, copy);
    let twin = enchant_twin(&mut s, copy);
    activate(&mut s, copy, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    bolt(&mut s, copy);
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, twin), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(twin_tokens(&s, "Runeclaw Bear").len(), 1);
}

/// An opponent's enchanted creature gives its controller the ability.
#[test]
fn twin_the_enchanted_creatures_controller_activates_it() {
    let mut s = twin_setup();
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, theirs);
    enchant_twin(&mut s, theirs);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, theirs));
    let card = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    s.pass_priority();
    assert!(can_activate(&s, theirs));
    activate(&mut s, theirs, 0);
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 2);
    assert!(twin_tokens(&s, "Gray Ogre").is_empty());
}

/// Countering the delayed exile trigger (CR 603.7) lets the token stay.
#[test]
fn twin_countering_the_delayed_trigger_keeps_the_token() {
    let mut s = five_color_setup(&["Splinter Twin", "Gray Ogre", "Consign to Memory", "Stifle"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    enchant_twin(&mut s, ogre);
    activate(&mut s, ogre, 0);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    let trigger = s
        .game()
        .state
        .stack_objects
        .iter()
        .find(|object| matches!(object, StackObject::TriggeredAbility(_)))
        .map(|object| Target::StackAbility(object.id()))
        .expect("the delayed trigger is on the stack");
    s.set_player_mana_pool(1, "U");
    for name in ["Consign to Memory", "Stifle"] {
        let mut s = s.clone();
        let counter = force_new_card_in_hand(&mut s, 1, name);
        s.pass_priority();
        cast_card(&mut s, counter);
        if name == "Consign to Memory" {
            choose_mode(&mut s, 0);
        }
        assert!(s.choose_target(trigger));
        settle(&mut s);
        s.advance_to_active_step(1, StepKind::End);
        settle(&mut s);
        let token = twin_tokens(&s, "Gray Ogre");
        assert_eq!(token.len(), 1);
        assert!(keywords(&s, token[0]).has(Keyword::Haste));
    }
}

/// A token copy of a Flesh Duplicate copies its vanishing 3 exception
/// (CR 707.9b), so it enters with three time counters (CR 702.63a).
#[test]
fn twin_copy_of_flesh_duplicate_keeps_vanishing() {
    let mut s = twin_setup();
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, "Flesh Duplicate");
    cast_card(&mut s, card);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let flesh = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    clear_summoning_sickness(&mut s, flesh);
    enchant_twin(&mut s, flesh);
    activate(&mut s, flesh, 0);
    settle(&mut s);
    let token = twin_tokens(&s, "Gray Ogre");
    assert_eq!(token.len(), 1);
    assert!(keywords(&s, token[0]).has(Keyword::Haste));
    assert!(current_object(&s, permanent(&s, token[0]).object)
        .statics
        .contains(&StaticAbility::Vanishing(3)));
    assert_eq!(counters_of(&s, token[0], CounterKind::Time), 3);
}

#[test]
fn twin_copies_a_token_and_exiles_it_at_the_following_end_step() {
    use crate::support::{game::set_counters, inspect::card_of};
    use managym::state::effect::{EffectDuration, Modification};

    let mut s = five_color_setup(&["Splinter Twin"]);
    let cadet = s
        .game_mut()
        .create_token("token.cadet", PlayerId(0))
        .unwrap();
    let expected = s.game().characteristics(cadet).pt();
    set_counters(&mut s, cadet, CounterKind::PlusOnePlusOne, 2);
    clear_summoning_sickness(&mut s, cadet);
    enchant_twin(&mut s, cadet);
    s.advance_to_active_step(0, StepKind::End);
    activate(&mut s, cadet, 0);
    settle(&mut s);
    let copy = twin_tokens(&s, "Cadet")
        .into_iter()
        .find(|&id| id != cadet)
        .unwrap();
    assert_eq!(s.game().characteristics(copy).pt(), expected);
    assert!(keywords(&s, copy).has(Keyword::Haste));
    let original = card_of(&s, cadet);
    move_card(&mut s, original, ZoneType::Exile);
    let affected = s.game().affected_permanent(copy).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    assert_eq!(s.battlefield_permanents_named(1, "Cadet"), [copy]);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.battlefield_permanents_named(1, "Cadet"), [copy]);
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Cadet").is_empty());
    assert!(s
        .battlefield_permanents_named(0, "Splinter Twin")
        .is_empty());
}

#[test]
fn twin_token_runs_entry_instead_of_copying_old_choices() {
    use crate::support::{
        inspect::{hand, permanent_of, top_spell},
        play::choose_entry_value,
    };
    let mut s = five_color_setup(&[
        "Splinter Twin",
        "Gnarlid Colony",
        "Wall of Omens",
        "Adaptive Automaton",
        "Mossborn Hydra",
    ]);
    let colony = cast(&mut s, "Gnarlid Colony");
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    spend_colorless(&mut s);
    assert!(top_spell(&s).kicked);
    settle(&mut s);
    let colony = permanent_of(&s, colony).unwrap();
    assert_eq!(counters_of(&s, colony, CounterKind::PlusOnePlusOne), 2);

    let wall = s.force_permanent_on_battlefield(0, "Wall of Omens");
    let hydra = cast(&mut s, "Mossborn Hydra");
    settle(&mut s);
    let hydra = permanent_of(&s, hydra).unwrap();
    let automaton = cast(&mut s, "Adaptive Automaton");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    let automaton = permanent_of(&s, automaton).unwrap();
    for (creature, name) in [
        (colony, "Gnarlid Colony"),
        (wall, "Wall of Omens"),
        (automaton, "Adaptive Automaton"),
        (hydra, "Mossborn Hydra"),
    ] {
        s.set_player_mana_pool(0, "2RR");
        clear_summoning_sickness(&mut s, creature);
        enchant_twin(&mut s, creature);
        let before = hand(&s, 0).len();
        activate(&mut s, creature, 0);
        resolve_top(&mut s);
        if creature == automaton {
            choose_entry_value(&mut s, "Goblin");
        }
        settle(&mut s);
        let [copy] = twin_tokens(&s, name)[..] else {
            panic!("expected exactly one token")
        };
        assert_eq!(
            counters_of(&s, copy, CounterKind::PlusOnePlusOne),
            i32::from(creature == hydra)
        );
        assert_eq!(hand(&s, 0).len(), before + usize::from(creature == wall));
        if creature == automaton {
            assert!(s.game().characteristics(copy).has_subtype("Goblin"));
            assert!(!s.game().characteristics(copy).has_subtype("Elf"));
        }
    }
}

#[test]
fn twin_legendary_token_invokes_the_legend_rule() {
    use crate::support::inspect::card_of;
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&["Splinter Twin", "Geralf, Visionary Stitcher"]);
    let legend = s.force_permanent_on_battlefield(0, "Geralf, Visionary Stitcher");
    let original = card_of(&s, legend);
    clear_summoning_sickness(&mut s, legend);
    enchant_twin(&mut s, legend);
    activate(&mut s, legend, 1);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    let mut keep_original = s.clone();
    keep_original.step_action(0);
    s.step_action(1);
    let branch = [&s, &keep_original];
    assert!(branch
        .iter()
        .any(|s| zone_of(s, original) == Some(ZoneType::Graveyard)));
    assert!(branch
        .iter()
        .any(|s| zone_of(s, original) == Some(ZoneType::Battlefield)));
    for line in branch {
        assert_eq!(
            line.battlefield_permanents_named(0, "Geralf, Visionary Stitcher")
                .len(),
            1
        );
    }
}

#[test]
fn twin_token_uses_zero_for_x() {
    use crate::support::inspect::{observed, permanent_of, top_spell};

    let mut s = five_color_setup(&["Splinter Twin", "Wildwood Scourge", "Anthem of Champions"]);
    s.force_permanent_on_battlefield(0, "Anthem of Champions");
    let scourge = cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 4);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).x, 4);
    settle(&mut s);
    let original = permanent_of(&s, scourge).unwrap();
    assert_eq!(counters_of(&s, original, CounterKind::PlusOnePlusOne), 4);
    clear_summoning_sickness(&mut s, original);
    enchant_twin(&mut s, original);
    activate(&mut s, original, 0);
    settle(&mut s);
    let [copy] = twin_tokens(&s, "Wildwood Scourge")[..] else {
        panic!("expected a Scourge token");
    };
    assert_eq!(observed(&s, copy).mana_value(), 1);
    assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn battle_rattle_shaman_pumps_before_attackers_in_each_combat() {
    use crate::support::{
        game::combat_priority_setup,
        play::{choose_mode, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::{AdditionalCombat, StepKind},
        state::game_object::Target,
    };

    let mut s = combat_priority_setup(&["Battle-Rattle Shaman", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Battle-Rattle Shaman");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    for power in [4, 6] {
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 0);
        settle(&mut s);
        assert_eq!(s.current_step(), StepKind::BeginningOfCombat);
        assert_eq!(s.game().characteristics(ogre).power, power);
        s.advance_to_active_step(0, StepKind::EndOfCombat);
    }
}

#[test]
fn training_grounds_only_reduces_generic_mana_without_adding_a_fee() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{card_of, tapped, top_activation},
        play::{activate, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, PaymentCost},
        card::ActivatedAbilityDefinition,
        mana::ManaCost,
        payment::How,
    };
    for (printed, pool, paid) in [("2G", "G", 1), ("2", "1", 1), ("RR", "RR", 2), ("0", "", 0)] {
        let mut s = five_color_unfunded_setup(&["Training Grounds", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Training Grounds");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let source = card_of(&s, ogre);
        s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            mana_cost: ManaCost::parse(printed),
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        }];
        clear_summoning_sickness(&mut s, ogre);
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, ogre, 0);
        spend_colorless(&mut s);
        assert_eq!(top_activation(&s).paid.total(), paid, "{printed}");
        assert!(tapped(&s, ogre), "{printed}");
    }
}

#[test]
fn training_grounds_reduces_announced_x_without_changing_x_or_colored_mana() {
    use crate::support::{
        inspect::{mode_labels, top_activation},
        play::offers_ability,
    };
    use managym::{decision::Command, state::mana::Color};

    let (mut s, ogre) = training_grounds_x_activation("{X}{B}{B}", 1);
    s.set_player_mana_pool(0, "5");
    assert!(!offers_ability(&mut s, ogre, 0));

    // Issue an object address for the Ogre while it is a legal Bolt target.
    let _bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    let frame = s.game().semantic_decision_frame().unwrap();
    let [address] = frame.object_candidates.as_slice() else {
        panic!("expected the Ogre's object address");
    };

    s.set_player_mana_pool(0, "3BB");
    activate(&mut s, ogre, 0);
    assert_eq!(mode_labels(&s), x_labels(0..=5));
    let frame = s.game().semantic_decision_frame().unwrap();
    let command = Command {
        command_id: "training-grounds-x-five".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[5].id.0,
        object_preconditions: vec![address.clone()],
    };
    s.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
        spend_colorless(s);
        let paid = &top_activation(s).paid;
        assert_eq!(paid.total(), 5);
        assert_eq!(
            paid.mana()
                .iter()
                .filter(|unit| unit.color == Color::Black as u8)
                .count(),
            2
        );
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        settle(s);
        s.assert_life(0, 25);
    });
}

fn training_grounds_x_activation(printed: &str, grounds: usize) -> (Scenario, PermanentId) {
    use crate::support::{game::five_color_unfunded_setup, inspect::card_of};
    use managym::state::{
        ability::{Effect, EffectValue},
        card::ActivatedAbilityDefinition,
        mana::ManaCost,
    };

    let mut s = five_color_unfunded_setup(&["Training Grounds", "Gray Ogre", "Lightning Bolt"]);
    for _ in 0..grounds {
        s.force_permanent_on_battlefield(0, "Training Grounds");
    }
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(printed),
        effects: vec![Effect::gain_life(EffectValue::X)],
        ..Default::default()
    }];
    (s, ogre)
}

fn x_labels(values: std::ops::RangeInclusive<usize>) -> Vec<String> {
    values.map(|x| format!("X = {x}")).collect()
}

#[test]
fn training_grounds_floors_announced_generic_x_costs() {
    use crate::support::inspect::{mode_labels, top_activation};

    for (printed, grounds, pool, prices) in [
        ("{X}", 1, "3", &[0, 1, 1, 1, 2, 3][..]),
        ("{2}{X}", 1, "3", &[1, 1, 2, 3][..]),
        ("{X}{X}", 2, "2", &[0, 1, 1, 2][..]),
    ] {
        let (mut s, ogre) = training_grounds_x_activation(printed, grounds);
        s.set_player_mana_pool(0, pool);
        activate(&mut s, ogre, 0);
        assert_eq!(mode_labels(&s), x_labels(0..=prices.len() - 1), "{printed}");
        for (x, &price) in prices.iter().enumerate() {
            let mut line = s.clone();
            choose_mode(&mut line, x);
            spend_colorless(&mut line);
            assert_eq!(
                top_activation(&line).paid.total(),
                price,
                "{printed}, X={x}"
            );
        }
    }
}

#[test]
fn training_grounds_preserves_constrained_mana_when_pricing_x() {
    use crate::support::{
        inspect::{mode_labels, top_activation},
        play::offers_ability,
    };
    use managym::state::mana::Color;

    for (printed, missing, pool, pip) in [
        ("{X}{B/G}", "3", "2B", Color::Black),
        ("{X}{B/G}", "3", "2G", Color::Green),
        ("{X}{C}", "GGG", "3", Color::Colorless),
    ] {
        let (mut s, ogre) = training_grounds_x_activation(printed, 1);
        s.set_player_mana_pool(0, missing);
        assert!(!offers_ability(&mut s, ogre, 0), "{printed} with {missing}");
        s.set_player_mana_pool(0, pool);
        let restricted =
            Mana::restricted_to(ManaRestriction::spell(["Lesson"]), [0, 0, 0, 0, 0, 2]);
        s.game_mut().state.players[0]
            .mana_pool
            .add(&restricted, None);
        activate(&mut s, ogre, 0);
        assert_eq!(mode_labels(&s), x_labels(0..=4), "{printed} with {pool}");
        choose_mode(&mut s, 4);
        spend_colorless(&mut s);
        let paid = &top_activation(&s).paid;
        assert_eq!(paid.total(), 3);
        assert!(paid.mana().iter().any(|unit| unit.color == pip as u8));
        let remaining = &s.game().state.players[0].mana_pool;
        assert_eq!(remaining.total(), 2);
        assert_eq!(remaining.classes(), restricted.classes());
    }
}

#[test]
fn training_grounds_reduces_announced_waterbend_x() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, mode_labels, tapped, top_activation},
    };
    use managym::state::payment::{How, Toward};

    let katara = "Katara, Water Tribe's Hope";
    let mut s = five_color_unfunded_setup(&["Training Grounds", katara, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Training Grounds");
    let katara = s.force_permanent_on_battlefield(0, katara);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, katara, 0);
    assert_eq!(mode_labels(&s), x_labels(1..=4));
    choose_mode(&mut s, 4);
    assert!(s.choose_waterbend_tap(ogre));
    assert!(s.choose_waterbend_tap(katara));
    let paid = &top_activation(&s).paid;
    assert_eq!(paid.total(), 0);
    assert_eq!(
        paid.contributed(How::Tapped, Toward::Waterbend)
            .collect::<Vec<_>>(),
        [card_of(&s, ogre), card_of(&s, katara)]
    );
    assert!(tapped(&s, ogre) && tapped(&s, katara));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
}

#[test]
fn training_grounds_does_not_reduce_cycling_or_unearth() {
    use crate::support::game::{five_color_unfunded_setup, plant_in_graveyard};

    for (name, zone, short, full) in [
        ("Giant Koi", ZoneType::Hand, "1", "2"),
        ("Cityscape Leveler", ZoneType::Graveyard, "6", "8"),
    ] {
        let mut s = five_color_unfunded_setup(&["Training Grounds", name]);
        s.force_permanent_on_battlefield(0, "Training Grounds");
        let object = match zone {
            ZoneType::Hand => move_to_hand(&mut s, name),
            _ => plant_in_graveyard(&mut s, 0, name),
        };
        for (mana, expected) in [(short, false), (full, true)] {
            s.set_player_mana_pool(0, mana);
            s.game_mut().scenario_refresh_priority().unwrap();
            assert_eq!(
                s.action_space().actions.iter().any(|action| {
                    matches!(action, Action::ActivateCardAbility { object: id, .. } if *id == object)
                }),
                expected, "{name} with {mana}"
            );
        }
    }
}

#[test]
fn training_grounds_reduces_waterbend_activations_but_not_spell_kicker() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::top_spell,
        play::{activate, offers_ability, spend_colorless},
    };

    let mut s =
        five_color_unfunded_setup(&["Training Grounds", "Giant Koi", "Spirit Water Revival"]);
    s.force_permanent_on_battlefield(0, "Training Grounds");
    let koi = s.force_permanent_on_battlefield(0, "Giant Koi");
    s.set_player_mana_pool(0, "1");
    assert!(offers_ability(&mut s, koi, 1));
    activate(&mut s, koi, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    let revival = move_to_hand(&mut s, "Spirit Water Revival");
    s.set_player_mana_pool(0, "4UU");
    cast_card(&mut s, revival);
    spend_colorless(&mut s);
    assert!(
        !top_spell(&s).kicked,
        "four generic mana and a Koi cannot pay an unreduced {{1}}+{{6}}"
    );
}

#[test]
fn training_grounds_does_not_reduce_a_payment_during_resolution() {
    use crate::support::game::five_color_unfunded_setup;

    let mut s =
        five_color_unfunded_setup(&["Training Grounds", "Giant Koi", "Waterbending Lesson"]);
    s.force_permanent_on_battlefield(0, "Training Grounds");
    let koi = s.force_permanent_on_battlefield(0, "Giant Koi");
    s.set_player_mana_pool(0, "3U");
    let lesson = cast(&mut s, "Waterbending Lesson");
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    // The lone Koi cannot waterbend {2} with no mana. The Lesson draws
    // three, then discards one rather than paying a discounted cost.
    assert!(!crate::support::inspect::tapped(&s, koi));
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Graveyard));
}

#[test]
fn eldrazi_temple_mana_pays_only_colorless_eldrazi() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::{
        mana::{Mana, SpendingContext},
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Eldrazi Temple",
        "Three Tree Mascot",
        "Chomping Changeling",
        "Gray Ogre",
    ]);
    let temple = s.force_permanent_on_battlefield(0, "Eldrazi Temple");
    // Changelings are Eldrazi; only the colorless one qualifies.
    let colorless = s.force_permanent_on_battlefield(0, "Three Tree Mascot");
    let outputs = s.game().characteristics(temple).activated_abilities[1]
        .mana_choices()
        .unwrap();
    let (class, amounts) = outputs[0].amounts_by_class().nth(1).unwrap();
    assert_eq!(amounts[5], 2);
    let restriction = class.unwrap().restriction.clone().unwrap();
    assert_eq!(
        restriction.describe(),
        "colorless Eldrazi spells or abilities of colorless Eldrazi"
    );
    let purpose = s.game().characteristics(colorless).activated_abilities[0]
        .mana_cost
        .purpose
        .clone();
    assert!(restriction.allows(&purpose));
    // "Abilities of colorless Eldrazi" names permanents (CR 109.2).
    let SpendingContext::Activate { source, equip, .. } = purpose else {
        panic!("an activation");
    };
    assert!(!restriction.allows(&SpendingContext::Activate {
        zone: ZoneType::Hand,
        source,
        equip,
    }));
    assert_ne!(outputs[0], Mana::parse("CC"));
}

/// The mana as it is paid: {C}{C} is a colorless Eldrazi spell's whole cost,
/// and gives a green Eldrazi nothing.
#[test]
fn eldrazi_temple_pays_for_colorless_eldrazi_spells_only() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::castable,
    };

    let cases: [(&str, usize, bool); 3] = [
        ("Three Tree Mascot", 0, true),
        ("Chomping Changeling", 1, false),
        ("Chomping Changeling", 2, true),
    ];
    for (spell, forests, payable) in cases {
        let mut s = five_color_unfunded_setup(&["Eldrazi Temple", spell]);
        s.force_permanent_on_battlefield(0, "Eldrazi Temple");
        for _ in 0..forests {
            s.force_permanent_on_battlefield(0, "Forest");
        }
        let card = force_new_card_in_hand(&mut s, 0, spell);
        assert_eq!(
            castable(&mut s, card),
            payable,
            "{spell}, {forests} Forests"
        );
    }
}
