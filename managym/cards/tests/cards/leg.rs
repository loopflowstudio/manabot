//! Legends card behavior.

#[test]
fn darkness_prevents_all_combat_damage_but_no_other() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, bolt, cast, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Darkness", "Gray Ogre", "Hill Giant", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    cast(&mut s, "Darkness");
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
    bolt(&mut s, giant);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
}

mod sylvan_library {
    use crate::support::game::Scenario;
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::game_object::{ObjectId, PlayerId};
    use managym::state::zone::ZoneType;

    /// Seat 0 with Sylvan Library, asked at its draw step whether to draw.
    pub(super) fn sylvan(life: i32) -> Scenario {
        use crate::support::game::five_color_setup;
        use managym::flow::turn::StepKind;

        let mut s = five_color_setup(&["Sylvan Library"]);
        s.force_permanent_on_battlefield(0, "Sylvan Library");
        s.game_mut().state.players[0].life = life;
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        while s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        }
        s
    }

    pub(super) fn zone(s: &Scenario, zone: ZoneType) -> Vec<ObjectId> {
        s.game()
            .state
            .zones
            .zone_objects(zone, PlayerId(0))
            .iter()
            .copied()
            .collect()
    }

    /// Choose the first offered cards until none is asked for.
    pub(super) fn select_all(s: &mut Scenario) -> Vec<ObjectId> {
        let mut chosen = Vec::new();
        while let Some(&card) = crate::support::inspect::offered_cards(s).first() {
            chosen.push(card);
            crate::support::play::select_card(s, card);
        }
        chosen
    }

    pub(super) fn pay(s: &mut Scenario, pay: bool) {
        crate::support::play::choose(s, |action| match action {
            Action::PayCost { .. } => pay,
            Action::Decline { .. } => !pay,
            _ => false,
        });
    }
}

#[test]
fn sylvan_library_offers_only_cards_drawn_this_turn_and_takes_life_or_a_card_back() {
    use sylvan_library::{pay, sylvan, zone};
    use managym::state::zone::ZoneType;

    let mut s = sylvan(20);
    let before = zone(&s, ZoneType::Hand);
    let library = zone(&s, ZoneType::Library).len();
    s.step_action(0);
    let hand = zone(&s, ZoneType::Hand);
    assert_eq!(hand.len(), before.len() + 2);
    // The draw-step card and the two more, never the opening hand.
    let offered = crate::support::inspect::offered_cards(&s);
    assert!(offered.len() >= 2 && offered.iter().all(|card| hand.contains(card)));
    let turn_start = hand.len() - 3;
    assert!(offered.iter().all(|card| !hand[..turn_start].contains(card)));
    crate::support::play::select_card(&mut s, offered[0]);
    let next = crate::support::inspect::offered_cards(&s)[0];
    crate::support::play::select_card(&mut s, next);
    // Which of the two is decided first.
    sylvan_library::select_all(&mut s);
    pay(&mut s, true);
    pay(&mut s, false);
    assert_eq!(s.game().state.players[0].life, 16);
    assert_eq!(zone(&s, ZoneType::Hand).len(), before.len() + 1);
    assert_eq!(zone(&s, ZoneType::Library).len(), library - 1);
}

#[test]
fn sylvan_library_can_be_declined() {
    use sylvan_library::{sylvan, zone};
    use managym::state::zone::ZoneType;

    let mut s = sylvan(20);
    let before = zone(&s, ZoneType::Hand).len();
    s.step_action(1);
    assert_eq!(zone(&s, ZoneType::Hand).len(), before);
    assert_eq!(s.game().state.players[0].life, 20);
}

#[test]
fn sylvan_library_without_four_life_puts_both_cards_back() {
    use sylvan_library::{select_all, sylvan, zone};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::zone::ZoneType;

    let mut s = sylvan(3);
    let before = zone(&s, ZoneType::Hand).len();
    s.step_action(0);
    select_all(&mut s);
    while s.action_space().kind != ActionSpaceKind::Priority {
        sylvan_library::pay(&mut s, false);
        select_all(&mut s);
    }
    assert_eq!(s.game().state.players[0].life, 3);
    assert_eq!(zone(&s, ZoneType::Hand).len(), before);
}

#[test]
fn sylvan_library_with_one_card_drawn_asks_about_that_card_only() {
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;
    use sylvan_library::{pay, select_all, zone};

    let mut s = crate::support::game::five_color_setup(&["Sylvan Library"]);
    s.force_permanent_on_battlefield(0, "Sylvan Library");
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Upkeep);
    // Leave only the card the draw step takes.
    while zone(&s, ZoneType::Library).len() > 1 {
        let object = zone(&s, ZoneType::Library)[0];
        crate::support::game::move_card(&mut s, object, ZoneType::Graveyard);
    }
    let last = s
        .game()
        .state
        .zones
        .top(ZoneType::Library, PlayerId(0))
        .unwrap();
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
    while s.action_space().kind == ActionSpaceKind::Priority {
        s.pass_priority();
    }
    s.step_action(0);
    select_all(&mut s);
    pay(&mut s, false);
    assert_eq!(s.game().state.players[0].life, 20);
    let top = s.game().state.zones.top(ZoneType::Library, PlayerId(0));
    assert_eq!(top, Some(crate::support::inspect::now(&s, last)));
}
