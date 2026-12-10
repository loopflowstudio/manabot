use managym::{
    agent::action::{ActionSpaceKind, ActionType},
    flow::turn::StepKind,
    state::effect::Modification,
};

use crate::support::{game::*, inspect::card_of, play::resolve_top};

/// Gray Ogre (2/2) with 1 non-lethal damage, positioned before cleanup.
/// Needs 3 Mountains (2R cost), so we play one land per turn for 3 turns.
fn setup_damaged_creature_before_cleanup() -> (Scenario, managym::state::game_object::PermanentId) {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        111,
    );

    // Play one Mountain per turn for 3 turns to afford Gray Ogre (2R).
    for i in 0..3 {
        s.advance_to_active_step(0, StepKind::Main);
        s.force_card_in_hand(0, "Mountain");
        assert!(
            s.take_action_by_type(ActionType::PriorityPlayLand),
            "land play failed on turn {i}"
        );
        s.pass_priority();
        s.pass_priority();
    }

    // Cast Gray Ogre on turn 4.
    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Gray Ogre");
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    s.pass_priority();
    s.pass_priority();

    let ogre_id = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .next()
        .expect("ogre should be on battlefield");

    s.game_mut().state.permanents[ogre_id]
        .as_mut()
        .expect("permanent should exist")
        .damage = 1;

    s.advance_to_active_step(0, StepKind::End);
    (s, ogre_id)
}

/// CR 514.2 — Marked damage is removed from permanents during cleanup.
#[test]
fn cr_514_2_cleanup_clears_marked_damage() {
    let (mut s, ogre_id) = setup_damaged_creature_before_cleanup();

    s.pass_priority();
    s.pass_priority();
    // CR 514.1 precedes 514.2: excess cards are discarded before damage clears.
    while s.action_space().kind == ActionSpaceKind::Discard {
        assert_eq!(
            s.game().state.permanents[ogre_id].as_ref().unwrap().damage,
            1
        );
        s.step_action(0);
    }

    let damage_after = s.game().state.permanents[ogre_id]
        .as_ref()
        .expect("ogre should still exist")
        .damage;
    assert_eq!(damage_after, 0);
}

/// Negative: marked damage remains until cleanup actually happens.
#[test]
fn cr_514_negative_damage_not_cleared_before_cleanup() {
    let (s, ogre_id) = setup_damaged_creature_before_cleanup();

    let damage_before = s.game().state.permanents[ogre_id]
        .as_ref()
        .expect("ogre should still exist")
        .damage;
    assert_eq!(damage_before, 1);
}

/// A required legend choice alone opens priority, even with no death trigger.
#[test]
fn cr_514_3a_cleanup_grants_priority_after_a_legend_choice() {
    let mut s = five_color_unfunded_setup(&["Rhys the Redeemed"]);
    s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    let other = s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    until_end_of_turn(&mut s, other, Modification::Nonlegendary);
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    s.step_action(0);
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 514.3a — cleanup priority is still the same turn, so "this turn" facts
/// about damage taken and abilities used still hold.
#[test]
#[ignore = "acf673: cleanup clears turn history before it grants priority"]
fn cr_514_3a_turn_history_holds_during_cleanup_priority() {
    use crate::support::play::{activate, offers_ability, settle};
    use managym::state::{
        ability::Effect,
        card::{ActivatedAbilityDefinition, ActivationRestrictions},
    };

    let mut s = five_color_unfunded_setup(&["Rhys the Redeemed", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    let other = s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(&mut s, other, Modification::Nonlegendary);
    let object = card_of(&s, ogre);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: vec![Effect::gain_life(1)],
        restrictions: ActivationRestrictions::once_each_turn(),
        ..Default::default()
    }];
    let permanent = s.game_mut().state.permanents[ogre].as_mut().unwrap();
    permanent.damage = 1;
    permanent.damage_history.record_taken();
    activate(&mut s, ogre, 0);
    settle(&mut s);

    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    assert_eq!(s.current_step(), StepKind::Cleanup);
    s.step_action(0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);

    let history = s.game().state.permanents[ogre]
        .as_ref()
        .unwrap()
        .damage_history;
    assert!(history.taken_this_turn());
    assert!(!offers_ability(&mut s, ogre, 0));
}
