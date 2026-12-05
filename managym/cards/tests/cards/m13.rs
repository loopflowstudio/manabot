//! Tests for cards filed in `src/m13.rs`, in card order.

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
    let mut s = five_color_setup(&["Ajani, Caller of the Pride", "Gray Ogre"]);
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
    settle(&mut s);
    let cats = s.battlefield_permanents_named(0, "Cat Token");
    assert_eq!(cats.len(), 7);
    assert_eq!(s.game().characteristics(cats[0]).pt(), (2, 2));
}
