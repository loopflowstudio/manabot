//! Urza's Destiny card behavior.

#[test]
fn cr_701_23b_splinter_requires_the_public_match() {
    use crate::support::{
        game::{clear_hand, move_from_library, Scenario},
        inspect::{card_of, zone_of},
        play::{cast, resolve_top},
    };
    use managym::{
        agent::action::{Action, ActionType},
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = Scenario::new(
        crate::support::game::deck_of("Forest", "Splinter"),
        crate::support::game::deck(&[("Island", 36), ("Howling Mine", 4)]),
        161,
    );
    s.advance_to_active_step(0, StepKind::Main);
    clear_hand(&mut s, 1);
    let target = s.force_permanent_on_battlefield(1, "Howling Mine");
    let mine = card_of(&s, target);
    let graveyard = move_from_library(&mut s, 1, "Howling Mine", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "2GG");
    cast(&mut s, "Splinter");
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(&mut s);

    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|action| !matches!(action, Action::Decline { .. })));
    let public_offer = s
        .action_space()
        .actions
        .iter()
        .position(
            |action| matches!(action, Action::SelectCard { object, .. } if *object == graveyard),
        )
        .unwrap();
    s.step_action(public_offer);
    assert_eq!(zone_of(&s, graveyard), Some(ZoneType::Exile));

    for hidden_matches in 0..=2 {
        let mut branch = s.clone();
        for _ in 0..hidden_matches {
            let index = branch
                .action_space()
                .actions
                .iter()
                .position(|action| matches!(action, Action::SelectCard { .. }))
                .unwrap();
            branch.step_action(index);
        }
        assert!(branch.take_action_by_type(ActionType::DeclineChoice));
        branch.assert_zone_size(1, ZoneType::Exile, 2 + hidden_matches);
    }
}
