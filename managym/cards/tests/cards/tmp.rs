//! Tempest card behavior.

#[test]
fn foundations_spell_overrun() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Overrun", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Overrun");
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), (6, 6));
    assert!(s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(subject).pt(), (3, 3));
    assert!(!s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Trample));
}

/// CR 601.2c–d: Rolling Thunder names both targets on the stack, and the warded
/// one has become a target, before its damage is divided between them.
#[test]
fn rolling_thunder_names_its_targets_before_dividing_its_damage() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, Scenario},
        inspect::top_spell,
        play::{cast_card, choose, choose_mode, fork_choosing, pay_rest},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        state::game_object::{PlayerId, Target},
    };
    let mut s = five_color_unfunded_setup(&["Rolling Thunder", "Cackling Prowler", "Gray Ogre"]);
    let prowler = s.force_permanent_on_battlefield(1, "Cackling Prowler");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "5RR");
    let thunder = force_new_card_in_hand(&mut s, 0, "Rolling Thunder");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, thunder);
    choose_mode(&mut s, 5);
    assert!(s.choose_target(Target::Permanent(prowler)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal, "division");
    let targets = vec![Target::Permanent(prowler), Target::Permanent(ogre)];
    assert_eq!(top_spell(&s).targets, targets);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        assert_eq!(observation.stack_objects[0].targets.len(), 2, "{viewer:?}");
    }
    assert_eq!(s.game().state.pending_triggers.len(), 1, "ward waits");

    let finish = |mut s: Scenario| -> Vec<i32> {
        while s.action_space().kind != ActionSpaceKind::Priority {
            pay_rest(&mut s);
        }
        assert!(s.game().state.pending_triggers.is_empty());
        assert_eq!(
            s.game().state.stack_objects.len(),
            2,
            "ward goes above the spell"
        );
        top_spell(&s).target_divisions.clone()
    };
    let fork = fork_choosing(&s, |a| matches!(a, Action::ChooseMode { mode: 2, .. }));
    choose_mode(&mut s, 2);
    assert_eq!(finish(s), vec![2, 3]);
    assert_eq!(finish(fork), vec![2, 3]);
}
