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

    let mut s = super::combat_priority_setup(&["Fencing Ace", "Llanowar Elves"]);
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

    let mut s = super::combat_priority_setup(&["Youthful Knight"]);
    let knight = s.force_permanent_on_battlefield(0, "Youthful Knight");
    clear_summoning_sickness(&mut s, knight);
    until_end_of_turn(
        &mut s,
        knight,
        Modification::SetBasePt {
            power: Some(0.into()),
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
    until_end_of_turn(
        &mut s,
        knight,
        Modification::ModifyPt {
            power: 1.into(),
            toughness: 1.into(),
        },
    );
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
