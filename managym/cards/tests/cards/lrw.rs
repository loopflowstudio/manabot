#[test]
fn token_producer_imperious_perfect() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, enter_and_settle, settle},
    };
    let mut s = five_color_setup(&["Imperious Perfect"]);
    enter_and_settle(&mut s, "Imperious Perfect");
    let source = crate::support::inspect::permanent_named(&s, "Imperious Perfect");
    crate::support::game::clear_summoning_sickness(&mut s, source);
    activate(&mut s, source, 0);
    settle(&mut s);
    crate::assert_creature_tokens(
        &s,
        "Elf Warrior",
        1,
        (2, 2),
        &[managym::state::mana::Color::Green],
        &[],
    );
}

#[test]
fn cr_701_20c_silvergill_can_reveal_an_already_revealed_card() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast, command, settle, spend_colorless},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::event::GameEvent,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Telepathy", "Silvergill Adept", "Brineborn Cutthroat"]);
    s.force_permanent_on_battlefield(1, "Telepathy");
    let merfolk = force_new_card_in_hand(&mut s, 0, "Brineborn Cutthroat");
    let island = force_new_card_in_hand(&mut s, 0, "Island");
    force_new_card_in_hand(&mut s, 1, "Plains");
    let view = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(
        view.opponent_cards
            .iter()
            .filter(|c| c.zone == ZoneType::Hand)
            .count(),
        2
    );
    assert!(Observation::for_player(s.game(), PlayerId(0))
        .opponent_cards
        .iter()
        .all(|c| c.zone != ZoneType::Hand));
    let definition = s.game().state[merfolk].definition_id;
    let mut world = s.game().clone();
    world.determinize(PlayerId(1), 507).unwrap();
    assert_eq!(world.state[merfolk].definition_id, definition);

    let spell = cast(&mut s, "Silvergill Adept");
    let choice = s.action_space();
    assert!(choice
        .actions
        .iter()
        .any(|a| matches!(a, Action::PayCost { .. })));
    assert!(choice.actions.iter().all(
        |a| !matches!(a, Action::SelectCard { object, .. } if *object == island || *object == spell)
    ));
    let event_cursor = s.game().state.events.len();

    let mut mana = s.clone();
    command(&mut mana, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut mana);
    settle(&mut mana);
    assert!(mana
        .game()
        .state
        .events
        .iter()
        .skip(event_cursor)
        .all(|event| !matches!(event, GameEvent::CardRevealed { .. })));

    let (mut replay, _) = command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == merfolk),
    );
    for branch in [&mut s, &mut replay] {
        assert!(branch.game().state.events.iter().skip(event_cursor).any(|event|
            matches!(event, GameEvent::CardRevealed { owner: PlayerId(0), definition: id } if *id == definition)));
        spend_colorless(branch);
        settle(branch);
        assert!(branch
            .game()
            .state
            .zones
            .contains(merfolk, ZoneType::Hand, PlayerId(0)));
        assert_eq!(
            branch.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
            3
        );
    }
}

#[test]
fn silvergill_adept_adds_the_mana_branch_before_cost_reductions() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::now,
        play::{cast_card, settle, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Silvergill Adept", "Heartless Summoning"]);
    s.force_permanent_on_battlefield(0, "Heartless Summoning");
    let spell = move_to_hand(&mut s, "Silvergill Adept");
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == spell)));
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, spell);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|a| !matches!(a, Action::SelectCard { .. })));
    spend_colorless(&mut s);
    settle(&mut s);
    let zones = &s.game().state.zones;
    assert!(zones.contains(now(&s, spell), ZoneType::Graveyard, PlayerId(0)));
    assert_eq!(zones.size(ZoneType::Hand, PlayerId(0)), 1);
}
