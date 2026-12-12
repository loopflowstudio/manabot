//! Tests for cards filed in `src/arb.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, combat_priority_setup, five_color_setup, move_card},
    inspect::zone_of,
    play::{attack_with_group, cast, pass_until, settle},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{game_object::Target, zone::ZoneType},
};

/// Maelstrom Pulse destroys its target and every other permanent with the
/// same name, on either side, at once. A target gone before resolution
/// leaves the spell without a legal target, and nothing is destroyed.
#[test]
fn maelstrom_pulse_destroys_the_target_and_its_namesakes() {
    for target_leaves in [false, true] {
        let mut s = five_color_setup(&["Maelstrom Pulse", "Gray Ogre", "Hill Giant"]);
        let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let namesakes = [
            s.force_permanent_on_battlefield(1, "Gray Ogre"),
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
        ];
        let other = s.force_permanent_on_battlefield(1, "Hill Giant");
        cast(&mut s, "Maelstrom Pulse");
        assert!(s.choose_target(Target::Permanent(target)));
        if target_leaves {
            let object = s.game().permanent_object(target).unwrap();
            move_card(&mut s, object, ZoneType::Hand);
        }
        settle(&mut s);
        for namesake in namesakes {
            assert_eq!(
                s.game().state.permanents[namesake].is_some(),
                target_leaves,
                "namesakes survive only a fizzle"
            );
        }
        assert!(s.game().state.permanents[other].is_some());
    }
}

#[test]
fn maelstrom_pulse_checks_only_its_target_and_matches_actual_token_names() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{card_of, offered_targets, top_spell, zone_of},
        play::play_and_settle,
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::PlayerId,
    };

    let mut s = five_color_setup(&["Maelstrom Pulse", "Resolute Reinforcements"]);
    play_and_settle(&mut s, "Resolute Reinforcements");
    let [soldier] = s.battlefield_permanents_named(0, "Soldier Token")[..] else {
        panic!("Reinforcements makes a Soldier Token");
    };
    let namesake = s
        .game_mut()
        .create_token("token.soldier", PlayerId(1))
        .unwrap();
    let different_name = s
        .game_mut()
        .create_token("token.cat_1_1_w", PlayerId(1))
        .unwrap();
    let kept = card_of(&s, soldier);
    let destroyed = card_of(&s, namesake);
    let other = card_of(&s, different_name);
    for (permanent, keyword) in [
        (soldier, Keyword::Indestructible),
        (namesake, Keyword::Hexproof),
    ] {
        until_end_of_turn(
            &mut s,
            permanent,
            Modification::AddKeywords(Keywords::of(&[keyword])),
        );
    }
    cast(&mut s, "Maelstrom Pulse");
    assert!(!offered_targets(&s).contains(&Target::Permanent(namesake)));
    assert!(s.choose_target(Target::Permanent(soldier)));
    crate::support::play::spend_colorless(&mut s);
    assert_eq!(top_spell(&s).answers.chosen, [Target::Permanent(soldier)]);
    let mut illegal = s.clone();
    move_card(&mut illegal, kept, ZoneType::Exile);
    settle(&mut illegal);
    assert_eq!(zone_of(&illegal, destroyed), Some(ZoneType::Battlefield));
    settle(&mut s);
    assert_eq!(zone_of(&s, kept), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, destroyed), None);
    assert_eq!(zone_of(&s, other), Some(ZoneType::Battlefield));
}

/// Fight to the Death destroys every blocking creature and every blocked
/// creature (CR 509.1g-h) and leaves an unblocked attacker alone.
#[test]
fn fight_to_the_death_destroys_blockers_and_blocked_attackers_only() {
    let mut s = combat_priority_setup(&[
        "Fight to the Death",
        "Hill Giant",
        "Gray Ogre",
        "Wind Drake",
        "Wall of Stone",
    ]);
    s.force_permanent_on_battlefield(0, "Plains");
    let blocked = s.force_permanent_on_battlefield(0, "Hill Giant");
    let unblocked = s.force_permanent_on_battlefield(0, "Wind Drake");
    clear_summoning_sickness(&mut s, blocked);
    clear_summoning_sickness(&mut s, unblocked);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bystander = s.force_permanent_on_battlefield(1, "Wall of Stone");
    let cards: Vec<_> = [blocked, unblocked, blocker, bystander]
        .map(|p| crate::support::inspect::card_of(&s, p))
        .into();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[blocked, unblocked]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| {
                matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(at), .. }
                    if *b == blocker && *at == blocked)
            })
            .or_else(|| {
                s.action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::DeclareBlocker { attacker: None, .. }))
            })
            .expect("block or decline offer");
        s.step_action(index);
    }
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast(&mut s, "Fight to the Death");
    settle(&mut s);
    let zones: Vec<_> = cards.iter().map(|&c| zone_of(&s, c)).collect();
    assert_eq!(zones[0], Some(ZoneType::Graveyard), "blocked attacker");
    assert_eq!(zones[1], Some(ZoneType::Battlefield), "unblocked attacker");
    assert_eq!(zones[2], Some(ZoneType::Graveyard), "blocking creature");
    assert_eq!(zones[3], Some(ZoneType::Battlefield), "bystander");
}

/// Fight to the Death does nothing before blockers are declared; blocked and
/// blocking status outlives the other half of the pair (CR 509.1h, 506.4).
#[test]
fn fight_to_the_death_needs_declared_blocks_and_outlives_the_other_half() {
    #[derive(Clone, Copy)]
    enum Case {
        BeforeBlocks,
        BlockerGone,
        AttackerGone,
    }
    for case in [Case::BeforeBlocks, Case::BlockerGone, Case::AttackerGone] {
        let mut s = combat_priority_setup(&["Fight to the Death", "Hill Giant", "Wall of Stone"]);
        s.force_permanent_on_battlefield(0, "Plains");
        let attacker = s.force_permanent_on_battlefield(0, "Hill Giant");
        clear_summoning_sickness(&mut s, attacker);
        let blocker = s.force_permanent_on_battlefield(1, "Wall of Stone");
        let attacker_card = crate::support::inspect::card_of(&s, attacker);
        let blocker_card = crate::support::inspect::card_of(&s, blocker);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with_group(&mut s, &[attacker]);
        if !matches!(case, Case::BeforeBlocks) {
            pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| {
                    matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(at), .. }
                        if *b == blocker && *at == attacker)
                })
                .expect("block offer");
            s.step_action(index);
            while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
                s.step_action(0);
            }
        }
        if s.action_space().kind != ActionSpaceKind::Priority {
            pass_until(&mut s, ActionSpaceKind::Priority);
        }
        match case {
            Case::BlockerGone => {
                move_card(&mut s, blocker_card, ZoneType::Graveyard);
            }
            Case::AttackerGone => {
                move_card(&mut s, attacker_card, ZoneType::Graveyard);
            }
            Case::BeforeBlocks => {}
        }
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        cast(&mut s, "Fight to the Death");
        settle(&mut s);
        use crate::support::inspect::zone_of as z;
        match case {
            Case::BeforeBlocks => {
                assert_eq!(z(&s, attacker_card), Some(ZoneType::Battlefield));
                assert_eq!(z(&s, blocker_card), Some(ZoneType::Battlefield));
            }
            Case::BlockerGone => assert_eq!(z(&s, attacker_card), Some(ZoneType::Graveyard)),
            Case::AttackerGone => assert_eq!(z(&s, blocker_card), Some(ZoneType::Graveyard)),
        }
    }
}
