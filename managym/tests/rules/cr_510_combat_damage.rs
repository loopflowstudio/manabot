use managym::flow::turn::StepKind;

use crate::support::game::*;

/// CR 510.1c — Unblocked attackers deal combat damage to the defending player.
#[test]
fn cr_510_1c_unblocked_attacker_deals_player_damage() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 40)]),
        101,
    );
    s.setup_attacker_ready();
    s.declare_attack();

    let life_before = s.life(1);
    s.advance_to_active_step(0, StepKind::CombatDamage);

    assert_eq!(s.life(1), life_before - 1);
}

/// CR 510.1a — A blocked attacker assigns damage to creatures, not the defending player.
#[test]
fn cr_510_1a_blocked_attacker_does_not_damage_player() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        102,
    );
    s.play_land_and_cast_creature(0, "Forest", "Llanowar Elves");
    s.advance_to_active_step(1, StepKind::Main);
    s.play_land_and_cast_creature(1, "Forest", "Llanowar Elves");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();

    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();

    let life_before = s.life(1);
    s.advance_to_active_step(0, StepKind::CombatDamage);

    assert_eq!(s.life(1), life_before);
}

#[test]
fn cr_510_1c_double_striker_stays_blocked_when_its_blocker_dies() {
    use crate::support::inspect::{card_of, zone_of};
    use managym::state::zone::ZoneType;

    let mut s = combat_priority_setup(&["Fencing Ace", "Llanowar Elves"]);
    let ace = s.force_permanent_on_battlefield(0, "Fencing Ace");
    let blocker = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let blocker = card_of(&s, blocker);
    clear_summoning_sickness(&mut s, ace);
    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();

    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(zone_of(&s, blocker), Some(ZoneType::Graveyard));
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 20);
}

#[test]
fn cr_510_4_zero_power_first_striker_still_creates_two_damage_steps() {
    use managym::state::effect::Modification;

    let mut s = combat_priority_setup(&["Youthful Knight"]);
    let knight = s.force_permanent_on_battlefield(0, "Youthful Knight");
    clear_summoning_sickness(&mut s, knight);
    until_end_of_turn(
        &mut s,
        knight,
        Modification::SetBasePt {
            power: Some(0),
            toughness: None,
        },
    );
    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();

    s.advance_to_step(StepKind::CombatDamage);
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .in_first_strike_damage_step());
    s.assert_life(1, 20);
    until_end_of_turn(&mut s, knight, Modification::pump(1, 1));
    assert_eq!(s.game().characteristics(knight).pt(), (1, 2));
    s.pass_priority();
    assert_eq!(s.current_step(), StepKind::CombatDamage);
    assert!(!s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .in_first_strike_damage_step());
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 20);
}

/// Negative: if no attacker is declared, no combat damage is dealt to players.
#[test]
fn cr_510_negative_no_attacker_means_no_player_damage() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 40)]),
        101,
    );
    s.setup_attacker_ready();
    s.decline_attack();

    let life_before = s.life(1);
    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    s.pass_priority();
    s.pass_priority();

    assert_eq!(s.current_step(), StepKind::EndOfCombat);
    assert_eq!(s.life(1), life_before);
}

// Release notes: fdn/damage-assignment-order #1 (CR 510.1c, 510.2)
#[test]
fn cr_510_1c_elvish_regrower_damage_split() {
    use crate::support::play::{attack_with, choose_mode};
    use managym::{
        agent::action::ActionSpaceKind,
        flow::{
            decision::Decision,
            event::{DamageTarget, GameEvent},
        },
    };

    let mut first_blockers = Vec::new();
    for (first, second) in [
        ("Vampire Spawn", "Helpful Hunter"),
        ("Helpful Hunter", "Vampire Spawn"),
    ] {
        let mut s = five_color_setup(&["Elvish Regrower", "Vampire Spawn", "Helpful Hunter"]);
        let regrower = s.force_permanent_on_battlefield(0, "Elvish Regrower");
        let first_id = s.force_permanent_on_battlefield(1, first);
        let second_id = s.force_permanent_on_battlefield(1, second);
        let (spawn, hunter) = if first == "Vampire Spawn" {
            (first_id, second_id)
        } else {
            (second_id, first_id)
        };
        clear_summoning_sickness(&mut s, regrower);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, regrower);
        s.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
            "expected blocker declarations".to_string(),
        );
        s.declare_block();
        s.declare_block();

        s.advance_to_step(StepKind::CombatDamage);
        let Decision::AssignCombatDamage { blocker, .. } =
            &s.game().state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("expected combat damage choice");
        };
        let first_is_spawn = s.game().state.permanent_of(*blocker) == Some(spawn);
        first_blockers.push(first_is_spawn);
        for to_spawn in 0..=4 {
            let mut branch = s.clone();
            choose_mode(
                &mut branch,
                if first_is_spawn {
                    to_spawn
                } else {
                    4 - to_spawn
                },
            );
            let damage = branch.drain_events();
            let dealt_to = |blocker| {
                damage
                    .iter()
                    .filter_map(|event| match event {
                        GameEvent::DamageDealt {
                            target: DamageTarget::Permanent(target),
                            amount,
                            combat: true,
                            ..
                        } if *target == blocker => Some(*amount as usize),
                        _ => None,
                    })
                    .sum::<usize>()
            };
            assert_eq!(dealt_to(spawn), to_spawn);
            assert_eq!(dealt_to(hunter), 4 - to_spawn);
            branch.assert_life(1, 20);
        }
    }
    assert_ne!(first_blockers[0], first_blockers[1]);
}

/// CR 510.2 / 704.5a — Combat damage and lifelink life gain happen together,
/// so a defender at 3 life who takes 3 while gaining 1 survives at 1.
#[test]
fn cr_510_2_lifelink_gain_and_combat_damage_are_checked_together() {
    use crate::support::play::{attack_with_group, choose};
    use managym::agent::action::{Action, ActionSpaceKind};

    let mut s = Scenario::new(
        deck(&[("Mountain", 30), ("Hill Giant", 5), ("Runeclaw Bear", 5)]),
        deck(&[("Plains", 35), ("Healer's Hawk", 5)]),
        5102,
    );
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let hawk = s.force_permanent_on_battlefield(1, "Healer's Hawk");
    clear_summoning_sickness(&mut s, giant);
    clear_summoning_sickness(&mut s, bear);
    s.game_mut().state.players[1].life = 3;

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[giant, bear]);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blockers".into(),
    );
    choose(&mut s, |a| {
        matches!(a, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
            if *blocker == hawk && *attacker == bear)
    });
    s.advance_to_active_step(0, StepKind::EndOfCombat);

    assert!(!s.game().is_game_over());
    assert_eq!(s.life(1), 1);
}

// Release notes: fdn/damage-assignment-order #2 (CR 702.19b, 702.2c)
#[test]
fn trample_requires_lethal_for_every_blocker_before_damage_reaches_the_defender() {
    use crate::support::play::{attack_with, choose_mode};
    use managym::{agent::action::Action, flow::decision::Decision, state::card::Keyword};
    for deathtouch in [false, true] {
        let mut s = five_color_setup(&["Eager Trufflesnout", "Helpful Hunter", "Gray Ogre"]);
        let boar = s.force_permanent_on_battlefield(0, "Eager Trufflesnout");
        s.force_permanent_on_battlefield(1, "Helpful Hunter");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, boar);
        if deathtouch {
            let boar = s.game().permanent_object(boar).unwrap();
            s.game_mut().state[boar]
                .keywords
                .insert(Keyword::Deathtouch);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, boar);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        s.declare_block();
        s.declare_block();
        s.advance_to_active_step(0, StepKind::CombatDamage);
        let mut short = s.clone();
        choose_mode(&mut short, 0);
        assert_eq!(
            short.life(1),
            20,
            "no excess after assigning zero to one blocker"
        );

        let mut chosen = 0;
        while let Some(Decision::AssignCombatDamage { blocker, last, .. }) = s
            .game()
            .state
            .suspended_decision
            .as_ref()
            .map(|s| &s.decision)
        {
            let expected = if deathtouch || s.game().state[*blocker].name == "Helpful Hunter" {
                1
            } else {
                2
            };
            let first = s
                .action_space()
                .actions
                .iter()
                .find_map(|action| match action {
                    Action::ChooseMode { mode, .. } => Some(*mode),
                    _ => None,
                });
            assert_eq!(first, Some(if *last { expected } else { 0 }));
            chosen += 1;
            choose_mode(&mut s, expected);
        }
        assert_eq!(chosen, 2);
        assert_eq!(s.life(1), if deathtouch { 18 } else { 19 });
    }
}
