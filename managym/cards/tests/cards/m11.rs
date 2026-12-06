//! Tests for cards filed in `src/m11.rs`.

use crate::support::{
    game::{five_color_setup, move_card, move_to_hand},
    inspect::{can_activate, can_activate_card, permanent_of, tapped},
    play::{activate_card, cast, settle},
};
use managym::{
    flow::turn::StepKind,
    state::{game_object::Target, zone::ZoneType},
};

#[test]
fn diminish_changes_base_stats_without_erasing_pump() {
    let mut s = five_color_setup(&["Diminish", "Giant Growth", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    for spell in ["Giant Growth", "Diminish"] {
        cast(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(giant)));
        settle(&mut s);
    }
    assert_eq!(s.game().characteristics(giant).pt(), (4, 4));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
}

#[test]
fn cr_113_6m_reassembling_skeleton_activates_only_from_graveyard() {
    let mut s = five_color_setup(&["Reassembling Skeleton"]);
    let card = move_to_hand(&mut s, "Reassembling Skeleton");
    assert!(!can_activate_card(&s, card));

    let exiled = move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, exiled));

    let graveyard = move_card(&mut s, exiled, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, graveyard));
    activate_card(&mut s, graveyard, 0);
    settle(&mut s);
    let entered = permanent_of(&s, graveyard).expect("Skeleton returned");
    assert!(tapped(&s, entered));
    // Untap it so the absence of an offer cannot be attributed to tap status.
    s.game_mut().state.permanents[entered]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, entered));
}

#[test]
fn cr_115_7e_redirect_can_swap_arc_trails_distinct_targets() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, has_action, top_spell, zone_of},
        play::{cast_card, resolve_top, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        experience::{RetargetSubjectView, StackRenderId},
        state::game_object::PlayerId,
    };

    let mut s = five_color_setup(&["Arc Trail", "Redirect", "Runeclaw Bear", "Llanowar Elves"]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let arc = move_to_hand(&mut s, "Arc Trail");
    cast_card(&mut s, arc);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert!(!s.choose_target(Target::Permanent(bear)));
    assert!(s.choose_target(Target::Permanent(elves)));
    spend_colorless(&mut s);
    let spell = top_spell(&s).object;
    let redirect = force_new_card_in_hand(&mut s, 0, "Redirect");
    cast_card(&mut s, redirect);
    assert!(s.choose_target(Target::StackSpell(spell)));
    resolve_top(&mut s);
    assert!(has_action(&s, |action| matches!(
        action,
        Action::Decline { .. }
    )));
    let mut unchanged = s.clone();
    while has_action(&unchanged, |action| {
        matches!(action, Action::Decline { .. })
    }) {
        crate::support::play::choose(&mut unchanged, |a| matches!(a, Action::Decline { .. }));
    }
    assert_eq!(
        top_spell(&unchanged).targets,
        [Target::Permanent(bear), Target::Permanent(elves)]
    );
    assert!(s.choose_target(Target::Permanent(elves)));
    let snapshot = s.snapshot();
    s.restore(&snapshot);
    let arc_trail = s
        .game()
        .state
        .stack_objects
        .iter()
        .find(|entry| entry.as_target() == Target::StackSpell(spell))
        .unwrap();
    assert_eq!(
        arc_trail.targets(),
        [Target::Permanent(bear), Target::Permanent(elves)]
    );
    let retarget = s
        .game()
        .decision_context(PlayerId(0))
        .unwrap()
        .retarget
        .unwrap();
    assert!(matches!(
        retarget.subject,
        RetargetSubjectView::Stack { id: StackRenderId(id), label }
            if id == u64::from(arc_trail.id().0) && label == "Arc Trail"
    ));
    assert!(s
        .game()
        .decision_context(PlayerId(1))
        .unwrap()
        .retarget
        .is_none());
    let [Some(chosen)] = retarget.chosen.as_slice() else {
        panic!("expected the first slot to hold Llanowar Elves");
    };
    assert_eq!(
        chosen.display_id,
        s.game().state.permanents[elves].as_ref().unwrap().id.0
    );
    assert!(retarget.keep.is_none());
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(
        top_spell(&s).targets,
        [Target::Permanent(elves), Target::Permanent(bear)]
    );
    settle(&mut s);
    assert_eq!(
        zone_of(&s, card_of(&unchanged, elves)),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(s.game().state.permanents[bear].as_ref().unwrap().damage, 1);
}
