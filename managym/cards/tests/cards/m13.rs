//! Tests for cards filed in `src/m13.rs`, in card order.
use crate::support::inspect::card_of;
use crate::support::play::spend_colorless;
use managym::state::ability::PaymentCost;
use managym::state::card::TextSwap;
use managym::state::game_object::PlayerId;
use managym::state::permission::LeaveStack;
use managym::state::zone::ZoneType;

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup},
    play::{activate, settle},
};

/// Krenko counts every Goblin its controller controls, itself included, as
/// the ability resolves: with one other Goblin it makes two, then four.
#[test]
fn krenko_makes_a_goblin_for_each_goblin_you_control() {
    let mut s = five_color_setup(&["Krenko, Mob Boss", "Fanatical Firebrand"]);
    let krenko = s.force_permanent_on_battlefield(0, "Krenko, Mob Boss");
    s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    s.force_permanent_on_battlefield(1, "Fanatical Firebrand");
    clear_summoning_sickness(&mut s, krenko);
    activate(&mut s, krenko, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
    s.game_mut().state.permanents[krenko]
        .as_mut()
        .unwrap()
        .tapped = false;
    activate(&mut s, krenko, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 6);
}

/// One activation on a board of 500 Goblins enters 500 tokens at once, then
/// declining with one leaves its interchangeable twins nothing to decide. Debug
/// builds once revalidated the whole board per entering token and per decline.
#[test]
fn krenko_doubles_a_wide_goblin_board_within_the_case_budget() {
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::game_object::PlayerId,
    };
    let started = std::time::Instant::now();
    let mut s = five_color_setup(&["Krenko, Mob Boss"]);
    let krenko = s.force_permanent_on_battlefield(0, "Krenko, Mob Boss");
    for _ in 0..499 {
        let token = s
            .game_mut()
            .create_token("token.goblin_1_1_r", PlayerId(0))
            .unwrap();
        clear_summoning_sickness(&mut s, token);
    }
    clear_summoning_sickness(&mut s, krenko);
    activate(&mut s, krenko, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 999);

    let game = s.game_mut();
    game.skip_trivial = true;
    while game
        .action_space()
        .is_some_and(|space| space.kind != ActionSpaceKind::DeclareAttacker)
    {
        let pass = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }))
            .expect("priority passes until attackers are declared");
        game.step(pass).unwrap();
    }
    let decline = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| matches!(action, Action::DeclareAttacker { attack: None, .. }))
        .unwrap();
    game.step(decline).unwrap();
    assert!(game
        .action_space()
        .is_none_or(|space| space.kind != ActionSpaceKind::DeclareAttacker));
    assert!(game
        .state
        .combat
        .as_ref()
        .is_none_or(|c| c.attackers().len() == 0));
    let elapsed = started.elapsed();
    assert!(elapsed.as_secs() < 30, "took {elapsed:?}");
}

/// Crusader of Odric's power and toughness are each the number of creatures
/// its controller controls (CR 604.3): on the battlefield, counting itself,
/// and in hand, read by the policy input's card row as well.
#[test]
fn crusader_of_odric_counts_creatures_on_and_off_the_battlefield() {
    use crate::support::game::force_new_card_in_hand;
    use managym::{agent::observation::Observation, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Crusader of Odric", "Gray Ogre"]);
    let crusader = s.force_permanent_on_battlefield(0, "Crusader of Odric");
    assert_eq!(s.game().characteristics(crusader).pt(), (1, 1));
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(s.game().characteristics(crusader).pt(), (3, 3));
    let in_hand = force_new_card_in_hand(&mut s, 0, "Crusader of Odric");
    assert_eq!(s.game().object_pt(in_hand), (3, 3));
    let view = Observation::for_player(s.game(), PlayerId(0));
    let row = view
        .agent_cards
        .iter()
        .find(|row| row.id == s.game().state[in_hand].id.0 as i32)
        .unwrap();
    assert_eq!(
        (row.characteristics.power, row.characteristics.toughness),
        (3, 3)
    );
}

#[test]
fn crusader_of_odric_dies_when_other_creatures_leave_it_with_lethal_damage() {
    use crate::support::{
        game::move_card,
        inspect::{permanent, zone_of},
        play::bolt,
    };

    let mut s = five_color_setup(&["Crusader of Odric", "Gray Ogre", "Lightning Bolt"]);
    let crusader = s.force_permanent_on_battlefield(0, "Crusader of Odric");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    let ogre = card_of(&s, s.battlefield_permanents_named(0, "Gray Ogre")[0]);
    let crusader_card = card_of(&s, crusader);
    bolt(&mut s, crusader);
    settle(&mut s);
    assert_eq!(permanent(&s, crusader).damage, 3);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    s.pass_priority();
    assert_eq!(zone_of(&s, crusader_card), Some(ZoneType::Graveyard));
}

#[test]
fn ajani_caller_of_the_pride_loyalty_abilities() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        inspect::{counters, counters_of, keywords},
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind, target::Target},
    };

    // +1 puts a +1/+1 counter on up to one target creature (and may choose zero).
    let mut s = five_color_setup(&["Ajani, Caller of the Pride", "Gray Ogre", "Lightning Bolt"]);
    let ajani = enter_battlefield(&mut s, "Ajani, Caller of the Pride");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 4);
    activate(&mut s, ajani, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 5);
    assert_eq!(counters(&s, ogre), 1);

    // Next turn, +1 may decline target and still add loyalty.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, ajani, 0);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 6);

    // -3 grants flying and double strike until end of turn.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, ajani, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 3);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert!(keywords(&s, ogre).has(Keyword::DoubleStrike));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!keywords(&s, ogre).has(Keyword::Flying));
    assert!(!keywords(&s, ogre).has(Keyword::DoubleStrike));

    // -8 creates X 2/2 white Cat creature tokens where X is your life total.
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, ajani, CounterKind::Loyalty, 9);
    s.game_mut().state.players[0].life = 7;
    activate(&mut s, ajani, 2);
    s.set_player_mana_pool(0, "R");
    crate::support::play::cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let cats = s.battlefield_permanents_named(0, "Cat Token");
    assert_eq!(cats.len(), 4);
    assert_eq!(s.game().characteristics(cats[0]).pt(), (2, 2));
}

#[test]
fn omniscience_cast_survives_sacrificing_its_permission_source() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, top_spell, zone_of},
        play::{cast_card, choose, settle},
    };
    use managym::agent::action::Action;
    use managym::state::{
        card::{AdditionalCost, SacrificeCost},
        player::ManaPayment,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Omniscience", "Divination", "Bear Cub"]);
    let omniscience = s.force_permanent_on_battlefield(0, "Omniscience");
    let source = card_of(&s, omniscience);
    s.force_permanent_on_battlefield(0, "Bear Cub");
    let spell = force_new_card_in_hand(&mut s, 0, "Divination");
    s.game_mut().state[spell]
        .additional_costs
        .push(AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::default(),
            count: 1,
            another: false,
            attached_to_source: false,
        })));
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == source),
    );
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&s).spent.total(), 0);
    assert_eq!(top_spell(&s).leave_stack, LeaveStack::Normal);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
}

#[test]
fn omniscience_offers_paid_and_free_casts_with_optional_costs() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::top_spell,
        play::{choose, fork_choosing, spend_named},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::cast_permission::PlayRoute,
        state::{mana::Color, player::ManaPayment, target::Target},
    };
    let mut s = five_color_unfunded_setup(&["Omniscience", "Burst Lightning"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Omniscience");
    }
    let burst = move_from_library(&mut s, 0, "Burst Lightning", ZoneType::Hand);
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let prices: Vec<_> = obs
        .action_space
        .actions
        .iter()
        .filter_map(|offer| offer.route_mana_value)
        .collect();
    assert_eq!(prices, [1, 0]);
    for (is_hand, price) in [(true, 1), (false, 0)] {
        let root = fork_choosing(
            &s,
            |a| matches!(a, Action::CastSpell { object, route: Some(chosen), .. } if *object == burst && (*chosen == PlayRoute::Hand) == is_hand),
        );
        for kicked in [false, true] {
            let mut branch = fork_choosing(&root, |a| {
                if kicked {
                    matches!(a, Action::PayCost { .. })
                } else {
                    matches!(a, Action::Decline { .. })
                }
            });
            assert!(branch.choose_target(Target::Player(PlayerId(1))));
            if branch.action_space().kind == managym::agent::action::ActionSpaceKind::PayOrNot {
                choose(&mut branch, |a| matches!(a, Action::PayCost { .. }));
            }
            let spell = top_spell(&branch);
            assert_eq!(spell.spent.mana().len(), price + if kicked { 4 } else { 0 });
            assert_eq!(spell.kicked, kicked);
            settle(&mut branch);
            assert_eq!(
                branch.game().state.players[1].life,
                if kicked { 16 } else { 18 }
            );
        }
    }

    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, route: Some(PlayRoute::Static { kind: None, .. }), .. } if *object == burst),
    );
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_named(&mut s, |label| label == "Spend {R} (expires at step end)");
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    assert!(spell.kicked);
    assert_eq!(
        spell
            .spent
            .mana()
            .iter()
            .map(|unit| unit.color)
            .collect::<Vec<_>>(),
        [
            Color::Red as u8,
            Color::Colorless as u8,
            Color::Colorless as u8,
            Color::Colorless as u8,
        ]
    );
    settle(&mut s);
    s.assert_life(1, 16);
}

#[test]
fn omniscience_preserves_sacrifices_and_fixes_printed_x_at_zero() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{can_cast, top_spell, zone_of},
        play::{choose, select_card},
    };
    use managym::{
        agent::action::Action,
        flow::cast_permission::PlayRoute,
        state::{
            card::SpellProfile,
            game_object::Target,
            payment::{How, Toward},
        },
    };
    let mut s = five_color_unfunded_setup(&[
        "Omniscience",
        "Archon's Glory",
        "Deadly Dispute",
        "Gray Ogre",
        "Scavenger Regent",
        "Path of Peril",
    ]);
    let omni = s.force_permanent_on_battlefield(0, "Omniscience");
    let dispute = move_from_library(&mut s, 0, "Deadly Dispute", ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, dispute));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let glory = move_from_library(&mut s, 0, "Archon's Glory", ZoneType::Hand);
    let regent = move_from_library(&mut s, 0, "Scavenger Regent", ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    for (spell, payer, reason) in [
        (dispute, ogre, Toward::Printed),
        (glory, omni, Toward::Bargain),
    ] {
        let mut branch = s.clone();
        choose(
            &mut branch,
            |a| matches!(a, Action::CastSpell {object, route: Some(PlayRoute::Static { kind: None, .. }), ..} if *object == spell),
        );
        if spell == glory {
            choose(&mut branch, |a| matches!(a, Action::PayCost { .. }));
            assert!(branch.choose_target(Target::Permanent(ogre)));
        }
        let paid = card_of(&branch, payer);
        select_card(&mut branch, paid);
        let stack = top_spell(&branch);
        assert_eq!(stack.spent.total(), 0);
        assert_eq!(
            stack
                .spent
                .contributed(How::Sacrificed, reason)
                .collect::<Vec<_>>(),
            [paid]
        );
        assert_eq!(zone_of(&branch, paid), Some(ZoneType::Graveyard));
    }
    s.set_player_mana_pool(0, "5BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell {object, route: Some(PlayRoute::Static { kind: None, .. }), profile: SpellProfile::Omen, ..} if *object == regent),
    );
    let spell = top_spell(&s);
    assert_eq!(spell.x, 0);
    assert_eq!(spell.spent.total(), 0);
    crate::support::play::settle(&mut s);

    let path = move_from_library(&mut s, 0, "Path of Peril", ZoneType::Hand);
    s.set_player_mana_pool(0, "4WB");
    s.game_mut().scenario_refresh_priority().unwrap();
    let free = |action: &Action| {
        matches!(action,
            Action::CastSpell { object, route: Some(PlayRoute::Static { kind: None, .. }), .. }
                if *object == path
        )
    };
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action,
            Action::CastSpell { object, profile: SpellProfile::Swapped(TextSwap::Cleave), route: None, .. }
                if *object == path
        )));
    assert!(s
        .action_space()
        .actions
        .iter()
        .filter(|action| free(action))
        .all(|action| matches!(
            action,
            Action::CastSpell {
                profile: SpellProfile::Front,
                ..
            }
        )));
    choose(&mut s, free);
    assert_eq!(top_spell(&s).spent.total(), 0);
}

#[test]
fn omniscience_gives_its_caster_the_first_free_cast_but_keeps_normal_timing() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library, move_to_hand},
        inspect::{can_cast, top_spell, zone_of},
        play::{cast_card, resolve_top},
    };
    use managym::{
        flow::turn::StepKind,
        state::{player::ManaPayment, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Omniscience", "Divination", "Disenchant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let omni = move_to_hand(&mut s, "Omniscience");
    let sorcery = move_to_hand(&mut s, "Divination");
    let removal = move_from_library(&mut s, 1, "Disenchant", ZoneType::Hand);
    s.set_player_mana_pool(0, "7UUU");
    s.set_player_mana_pool(1, "1W");
    cast_card(&mut s, omni);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, omni), Some(ZoneType::Battlefield));
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let mut opponent_priority = s.clone();
    opponent_priority.pass_priority();
    assert!(can_cast(&opponent_priority, removal));
    let mut end_step = s.clone();
    end_step.advance_to_active_step(0, StepKind::End);
    assert!(!can_cast(&end_step, sorcery));
    cast_card(&mut s, sorcery);
    assert_eq!(top_spell(&s).spent.total(), 0);
}

#[test]
fn archaeomancer_returns_an_instant_or_sorcery_from_the_graveyard() {
    use crate::support::play::{cast_owned, settle};
    let mut s = crate::support::game::five_color_setup(&["Archaeomancer", "Deduce"]);
    let deduce = crate::support::game::plant_in_graveyard(&mut s, 0, "Deduce");
    cast_owned(&mut s, "Archaeomancer");
    spend_colorless(&mut s);
    settle(&mut s);
    if s.choose_target(managym::state::game_object::Target::GraveyardCard(deduce)) {
        settle(&mut s);
    }
    assert_eq!(
        crate::support::inspect::zone_of(&s, deduce),
        Some(ZoneType::Hand)
    );
}
