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

#[test]
fn split_combat_damage_leaves_all_four_blockers_in_pyroclasm_range() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{attack_with, cast, choose_mode, settle, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Elvish Regrower", "Hill Giant", "Pyroclasm"]);
    let attacker = s.force_permanent_on_battlefield(0, "Elvish Regrower");
    let blockers: Vec<_> = (0..4)
        .map(|_| {
            let blocker = s.force_permanent_on_battlefield(1, "Hill Giant");
            card_of(&s, blocker)
        })
        .collect();
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blocker declarations".into(),
    );
    for _ in 0..4 {
        s.declare_block();
    }
    s.advance_to_step(StepKind::CombatDamage);
    for _ in 0..3 {
        choose_mode(&mut s, 1);
    }
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(blockers
        .iter()
        .all(|&card| zone_of(&s, card) == Some(ZoneType::Battlefield)));
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Pyroclasm");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(blockers
        .iter()
        .all(|&card| zone_of(&s, card) == Some(ZoneType::Graveyard)));
}

#[test]
fn cindermaw_prevents_lifelink_in_the_combat_damage_that_kills_it() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::attack_with,
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Giant Cindermaw", "Sun-Blessed Healer"]);
    let cindermaw = s.force_permanent_on_battlefield(0, "Giant Cindermaw");
    let cindermaw_card = card_of(&s, cindermaw);
    s.force_permanent_on_battlefield(1, "Sun-Blessed Healer");
    clear_summoning_sickness(&mut s, cindermaw);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, cindermaw);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blocker declarations".into(),
    );
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(zone_of(&s, cindermaw_card), Some(ZoneType::Graveyard));
    // Three points trample over the Healer's one toughness, with no life gain.
    s.assert_life(1, 17);
}

#[test]
fn bear_cub_assigns_damage_after_blockers_without_an_ordering_choice() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{attack_with, choose_mode},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::decision::Decision, state::game_object::PlayerId,
    };

    let mut s = combat_priority_setup(&["Bear Cub", "Glory Seeker"]);
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let seeker = s.force_permanent_on_battlefield(1, "Glory Seeker");
    let goblin = s
        .game_mut()
        .create_token("token.goblin_1_1_r", PlayerId(1))
        .unwrap();
    let goblin_card = card_of(&s, goblin);
    clear_summoning_sickness(&mut s, cub);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, cub);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let Some(Decision::AssignCombatDamage { .. }) = s
        .game()
        .state
        .suspended_decision
        .as_ref()
        .map(|d| &d.decision)
    else {
        panic!("the attacker assigns damage in the damage step");
    };
    // A single point to each is legal even though it is not lethal to Glory Seeker.
    choose_mode(&mut s, 1);
    assert_eq!(zone_of(&s, goblin_card), None);
    assert_eq!(
        s.game().state.permanents[seeker].as_ref().unwrap().damage,
        1
    );
}

#[test]
fn joust_through_kills_the_blocker_but_not_the_block() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{attack_with, cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = combat_priority_setup(&["Hill Giant", "Joust Through"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let attacker = s.force_permanent_on_battlefield(0, "Hill Giant");
    let blocker = s.force_permanent_on_battlefield(1, "Hill Giant");
    let blocker_card = card_of(&s, blocker);
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Joust Through");
    assert!(s.choose_target(Target::Permanent(blocker)));
    settle(&mut s);
    assert_eq!(zone_of(&s, blocker_card), Some(ZoneType::Graveyard));
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 20);
}

#[test]
fn twinblade_inspiring_paladin_deals_damage_once_in_each_damage_step() {
    use crate::support::play::{attack_with, cast, settle};
    use managym::state::card::Keyword;

    let mut s = combat_priority_setup(&["Inspiring Paladin", "Twinblade Blessing"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let paladin = s.force_permanent_on_battlefield(0, "Inspiring Paladin");
    clear_summoning_sickness(&mut s, paladin);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, paladin);
    s.set_player_mana_pool(0, "1WW");
    cast(&mut s, "Twinblade Blessing");
    settle(&mut s);
    let view = s.game().characteristics(paladin);
    assert!(view.keywords.has(Keyword::FirstStrike));
    assert!(view.keywords.has(Keyword::DoubleStrike));
    let power = view.pt().0;
    s.advance_to_step(StepKind::CombatDamage);
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .in_first_strike_damage_step());
    s.assert_life(1, 20 - power);
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 20 - 2 * power);
}

#[test]
fn twinblade_trufflesnout_tramples_in_both_damage_steps_and_makes_two_foods() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{attack_with, cast, choose_mode, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = combat_priority_setup(&["Eager Trufflesnout", "Twinblade Blessing", "Hill Giant"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let boar = s.force_permanent_on_battlefield(0, "Eager Trufflesnout");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    clear_summoning_sickness(&mut s, boar);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, boar);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "1WW");
    cast(&mut s, "Twinblade Blessing");
    assert!(s.choose_target(Target::Permanent(boar)));
    settle(&mut s);

    s.advance_to_step(StepKind::CombatDamage);
    choose_mode(&mut s, 3);
    settle(&mut s);
    s.assert_life(1, 19);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 15);
    assert!(s.game().state.permanents[boar].is_some());
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 2);
}

#[test]
fn threshold_after_blocks_does_not_free_cephalid_inkmage() {
    use crate::support::play::{attack_with, cast, settle, target_opponent};
    use managym::state::zone::ZoneType;

    let mut s = combat_priority_setup(&["Cephalid Inkmage", "Bear Cub", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let inkmage = s.force_permanent_on_battlefield(0, "Cephalid Inkmage");
    let cub = s.force_permanent_on_battlefield(1, "Bear Cub");
    clear_summoning_sickness(&mut s, inkmage);
    for _ in 0..6 {
        move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    }
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, inkmage);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 7);

    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 17);
    assert!(s.game().state.permanents[cub].is_none());
}

#[test]
fn ball_lightning_needs_five_damage_to_kill_elenda_after_lifelink() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{attack_with, choose_mode},
    };
    use managym::state::zone::ZoneType;

    let mut s = combat_priority_setup(&["Ball Lightning", "Elenda, Saint of Dusk"]);
    let lightning = s.force_permanent_on_battlefield(0, "Ball Lightning");
    let elenda = s.force_permanent_on_battlefield(1, "Elenda, Saint of Dusk");
    let elenda_card = card_of(&s, elenda);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, lightning);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(s.game().characteristics(elenda).pt(), (4, 4));
    for (to_elenda, expected_zone, life) in
        [(4, ZoneType::Battlefield, 22), (5, ZoneType::Graveyard, 23)]
    {
        let mut branch = s.clone();
        choose_mode(&mut branch, to_elenda);
        branch.advance_to_step(StepKind::EndOfCombat);
        branch.assert_life(1, life);
        assert_eq!(zone_of(&branch, elenda_card), Some(expected_zone));
    }
}

#[test]
fn herald_can_be_flashed_in_after_blockers_but_not_after_lethal_damage() {
    use crate::support::{
        inspect::{permanent_of, zone_of},
        play::{attack_with, cast_card, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = response_priority_setup(&["Hill Giant", "Herald of Eternal Dawn"]);
    s.game_mut().state.players[1].life = 3;
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let herald = move_from_library(&mut s, 1, "Herald of Eternal Dawn", ZoneType::Hand);
    clear_summoning_sickness(&mut s, giant);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.set_player_mana_pool(1, "4WWW");
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let mut late = s.clone();
    late.pass_priority();
    late.assert_winner(0);
    assert_eq!(zone_of(&late, herald), Some(ZoneType::Hand));

    cast_card(&mut s, herald);
    settle(&mut s);
    assert!(permanent_of(&s, herald).is_some());
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 0);
    assert!(!s.game().is_game_over());
}
