//! Tests for cards filed in `src/roe.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::zone_of;
use crate::support::{
    game::{five_color_setup, move_to_hand, Scenario},
    inspect::{can_cast, library_card, now, permanent_named},
    play::{activate_named, cast, cast_card, choose, enter_and_settle, settle, spend_named},
};
use managym::{
    agent::action::Action,
    state::{
        game_object::{ObjectId, PlayerId},
        mana::{Mana, ManaRestriction},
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

mod splinter_twin {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand, Scenario},
        inspect::{can_activate, counters_of, current_object, keywords, permanent},
        play::{
            activate, bolt, cast, cast_card, choose_mode, resolve_top, settle, spend_colorless,
        },
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            card::{Keyword, StaticAbility},
            game_object::{PermanentId, Target},
            permanent::CounterKind,
            stack_object::StackObject,
        },
    };

    fn setup() -> Scenario {
        five_color_setup(&[
            "Splinter Twin",
            "Gray Ogre",
            "Consign to Memory",
            "Flesh Duplicate",
            "Lightning Bolt",
        ])
    }

    /// Cast Splinter Twin from player 0's hand onto `creature`.
    fn enchant(s: &mut Scenario, creature: PermanentId) {
        cast(s, "Splinter Twin");
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(s);
        let twin = s.battlefield_permanents_named(0, "Splinter Twin")[0];
        let enchanted = permanent(s, creature).object;
        assert_eq!(permanent(s, twin).attached_object(), Some(enchanted));
    }

    /// Player 0's tokens named `name`.
    fn tokens(s: &Scenario, name: &str) -> Vec<PermanentId> {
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
    fn copies_the_enchanted_creature_until_the_next_end_step() {
        let mut s = setup();
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        enchant(&mut s, ogre);
        activate(&mut s, ogre, 0);
        settle(&mut s);
        assert!(permanent(&s, ogre).tapped);
        let token = tokens(&s, "Gray Ogre");
        assert_eq!(token.len(), 1);
        let view = s.game().characteristics(token[0]);
        assert!(keywords(&s, token[0]).has(Keyword::Haste));
        assert_eq!(view.pt(), (2, 2));
        assert!(view.activated_abilities.is_empty());

        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert!(tokens(&s, "Gray Ogre").is_empty());
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), vec![ogre]);
    }

    /// The ability copies the creature as it last existed (CR 707.4,
    /// 113.7a) when the creature dies in response.
    #[test]
    fn copies_last_known_information_after_the_creature_dies() {
        let mut s = setup();
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        enchant(&mut s, ogre);
        activate(&mut s, ogre, 0);
        bolt(&mut s, ogre);
        assert!(s.game().state.permanents[ogre].is_none());
        settle(&mut s);
        assert_eq!(tokens(&s, "Gray Ogre").len(), 1);
    }

    /// An opponent's enchanted creature gives its controller the ability.
    #[test]
    fn the_enchanted_creatures_controller_activates_it() {
        let mut s = setup();
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, theirs);
        enchant(&mut s, theirs);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_activate(&s, theirs));
        let card = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast_card(&mut s, card);
        spend_colorless(&mut s);
        s.pass_priority();
        assert!(can_activate(&s, theirs));
    }

    /// Consign to Memory counters the delayed exile trigger (CR 603.7), so
    /// the token stays.
    #[test]
    fn countering_the_delayed_trigger_keeps_the_token() {
        let mut s = setup();
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        enchant(&mut s, ogre);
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
        let consign = force_new_card_in_hand(&mut s, 1, "Consign to Memory");
        s.pass_priority();
        cast_card(&mut s, consign);
        choose_mode(&mut s, 0);
        assert!(s.choose_target(trigger));
        settle(&mut s);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(tokens(&s, "Gray Ogre").len(), 1);
    }

    /// A token copy of a Flesh Duplicate copies its vanishing 3 exception
    /// (CR 707.9b), so it enters with three time counters (CR 702.63a).
    #[test]
    fn a_copy_of_flesh_duplicate_keeps_vanishing() {
        let mut s = setup();
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = force_new_card_in_hand(&mut s, 0, "Flesh Duplicate");
        cast_card(&mut s, card);
        resolve_top(&mut s);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        let flesh = s.battlefield_permanents_named(0, "Gray Ogre")[0];
        clear_summoning_sickness(&mut s, flesh);
        enchant(&mut s, flesh);
        activate(&mut s, flesh, 0);
        settle(&mut s);
        let token = tokens(&s, "Gray Ogre");
        assert_eq!(token.len(), 1);
        assert!(current_object(&s, permanent(&s, token[0]).object)
            .statics
            .contains(&StaticAbility::Vanishing(3)));
        assert_eq!(counters_of(&s, token[0], CounterKind::Time), 3);
    }
}

/// CR 113.7a: Splinter Twin's granted ability resolves after its source dies
/// in response, copying the creature's last known information.
#[test]
fn splinter_twin_copies_a_creature_killed_in_response() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::card_of,
        play::{activate, bolt, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Splinter Twin", "Runeclaw Bear", "Lightning Bolt"]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let bear_card = card_of(&s, bear);
    clear_summoning_sickness(&mut s, bear);
    let twin = cast(&mut s, "Splinter Twin");
    assert!(s.choose_target(Target::Permanent(bear)));
    spend_colorless(&mut s);
    settle(&mut s);
    activate(&mut s, bear, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    bolt(&mut s, bear);
    settle(&mut s);
    assert_eq!(zone_of(&s, bear_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, twin), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Runeclaw Bear").len(), 1);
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
        .push(AdditionalCombat { attackers: None });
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
#[ignore = "c49852: activation discounts are applied before X is included in the cost"]
fn training_grounds_reduces_announced_x_without_changing_x_or_colored_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, top_activation},
        play::{activate, choose_mode, spend_colorless},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition, mana::ManaCost};

    let mut s = five_color_unfunded_setup(&["Training Grounds", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Training Grounds");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{X}{B}{B}"),
        effects: vec![Effect::gain_life(managym::state::ability::EffectValue::X)],
        ..Default::default()
    }];
    s.set_player_mana_pool(0, "3BB");
    activate(&mut s, ogre, 0);
    choose_mode(&mut s, 5);
    spend_colorless(&mut s);
    let paid = &top_activation(&s).paid;
    assert_eq!(paid.total(), 5);
    assert_eq!(
        paid.mana()
            .iter()
            .filter(|unit| unit.color == managym::state::mana::Color::Black as u8)
            .count(),
        2
    );
    settle(&mut s);
    s.assert_life(0, 25);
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
