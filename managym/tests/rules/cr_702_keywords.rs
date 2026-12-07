use std::collections::BTreeMap;

use managym::{
    agent::action::{Action, ActionSpaceKind, ActionType},
    flow::turn::StepKind,
    state::{
        ability::{Ability, Effect, ObjectSelector, TargetSpec, TriggerCondition, TriggerSubject},
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::{PermanentId, PlayerId, Target},
        zone::ZoneType,
    },
};

use crate::support::game::move_card;
use crate::support::{
    game::*,
    inspect::{
        card_of, find_owned_card_off_battlefield, keywords, offer_labels, permanent, zone_of,
    },
    play::{activate_first, attack_with_group, command, pass_until, select_card},
};

/// CR 702.9 — Creatures with flying can't be blocked except by flying/reach creatures.
#[test]
fn cr_702_flying_cant_be_blocked_by_ground() {
    let mut s = Scenario::new(
        deck_of("Island", "Wind Drake"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70201,
    );
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, drake);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);

    assert!(
        !s.action_space().actions.iter().any(|action| {
            matches!(
                action,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        }),
        "ground creature should not have a legal block action against flyer"
    );
}

/// CR 702.9 / negative — Non-flyers can be blocked by ground creatures.
#[test]
fn cr_702_flying_negative_nonflyer_is_blockable() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70202,
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, ogre);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);

    assert!(s.action_space().actions.iter().any(|action| {
        matches!(
            action,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    }));
}

/// CR 702.17 — Reach allows a creature to block creatures with flying.
#[test]
fn cr_702_reach_blocks_flying() {
    let mut s = Scenario::new(
        deck_of("Island", "Wind Drake"),
        deck_of("Forest", "Giant Spider"),
        70203,
    );
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    let _spider = s.force_permanent_on_battlefield(1, "Giant Spider");
    clear_summoning_sickness(&mut s, drake);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);

    assert!(s.action_space().actions.iter().any(|action| {
        matches!(
            action,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    }));
}

/// Negative: reach does not grant evasion while attacking.
#[test]
fn cr_702_reach_negative_no_attacking_evasion() {
    let mut s = Scenario::new(
        deck_of("Forest", "Giant Spider"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70204,
    );
    let spider = s.force_permanent_on_battlefield(0, "Giant Spider");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, spider);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);

    assert!(s.action_space().actions.iter().any(|action| {
        matches!(
            action,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    }));
}

/// CR 702.10 — Haste allows attacking on the turn the creature enters.
#[test]
fn cr_702_haste_can_attack_turn_it_enters() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Raging Goblin"),
        deck(&[("Mountain", 40)]),
        70205,
    );
    s.play_land_and_cast_creature(0, "Mountain", "Raging Goblin");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);

    assert!(s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::DeclareAttacker {
            attack: Some(_),
            ..
        }
    )));
}

/// Negative: non-haste creatures remain summoning sick.
#[test]
fn cr_702_haste_negative_nonhaste_cant_attack_immediately() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        70206,
    );
    s.play_land_and_cast_creature(0, "Forest", "Llanowar Elves");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);

    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::DeclareAttacker {
            attack: Some(_),
            ..
        }
    )));
}

/// CR 702.20 — Vigilance attackers don't tap.
#[test]
fn cr_702_vigilance_attacker_stays_untapped() {
    let mut s = Scenario::new(
        deck_of("Plains", "Serra Angel"),
        deck(&[("Mountain", 40)]),
        70207,
    );
    let serra = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, serra);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();

    assert!(
        !s.game().state.permanents[serra]
            .as_ref()
            .expect("serra should exist")
            .tapped
    );
}

/// Negative: non-vigilance attackers tap.
#[test]
fn cr_702_vigilance_negative_attacker_taps_without_vigilance() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        70208,
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();

    assert!(
        s.game().state.permanents[ogre]
            .as_ref()
            .expect("ogre should exist")
            .tapped
    );
}

/// CR 702.3 — Defender creatures can't attack.
#[test]
fn cr_702_defender_cant_attack() {
    let mut s = Scenario::new(
        BTreeMap::from([
            ("Mountain".to_string(), 20),
            ("Wall of Stone".to_string(), 10),
            ("Raging Goblin".to_string(), 10),
        ]),
        deck_of("Mountain", "Raging Goblin"),
        70209,
    );
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
    clear_summoning_sickness(&mut s, wall);
    clear_summoning_sickness(&mut s, goblin);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);

    assert!(!s.action_space().actions.iter().any(|action| {
        matches!(
            action,
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } if *permanent == wall
        )
    }));
    assert!(s.action_space().actions.iter().any(|action| {
        matches!(
            action,
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } if *permanent == goblin
        )
    }));
}

/// Defender can still block.
#[test]
fn cr_702_defender_can_block() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Raging Goblin"),
        deck_of("Mountain", "Wall of Stone"),
        70210,
    );
    let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
    let _wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    clear_summoning_sickness(&mut s, goblin);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);

    assert!(s.action_space().actions.iter().any(|action| {
        matches!(
            action,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    }));
}

/// CR 702.19 — Trample assigns excess damage to defending player.
#[test]
fn cr_702_trample_excess_hits_player() {
    let mut s = Scenario::new(
        deck_of("Forest", "War Mammoth"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70211,
    );
    let mammoth = s.force_permanent_on_battlefield(0, "War Mammoth");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, mammoth);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();

    let life_before = s.life(1);
    assign_lethal_then_rest_to_player(&mut s, "1 to Llanowar Elves, 2 to defending player");
    assert_eq!(s.life(1), life_before - 2);
}

/// Assigns the attacker's lethal 1 to its blocker and the rest to the
/// defending player. A combat assignment's mode is the blocker's amount.
fn assign_lethal_then_rest_to_player(s: &mut Scenario, label: &str) {
    pass_until(s, ActionSpaceKind::Modal);
    let labels = offer_labels(s);
    assert!(labels[0].contains(label), "{labels:?}");
    command(s, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    s.advance_to_active_step(0, StepKind::EndOfCombat);
}

/// Negative: without trample, excess damage isn't dealt to defending player.
#[test]
fn cr_702_trample_negative_no_excess_without_trample() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70212,
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, ogre);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();

    let life_before = s.life(1);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    assert_eq!(s.life(1), life_before);
}

/// Interaction: trample + deathtouch only needs 1 lethal damage assignment.
#[test]
fn cr_702_trample_with_deathtouch_assigns_one_lethal() {
    let mut s = Scenario::new(
        deck_of("Forest", "War Mammoth"),
        deck_of("Mountain", "Gray Ogre"),
        70213,
    );
    let mammoth = s.force_permanent_on_battlefield(0, "War Mammoth");
    let _ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, mammoth);
    let mammoth_card = s.game().state.permanents[mammoth]
        .as_ref()
        .expect("mammoth should exist")
        .object;
    s.game_mut().state[mammoth_card]
        .keywords
        .insert(Keyword::Deathtouch);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();

    let life_before = s.life(1);
    assign_lethal_then_rest_to_player(&mut s, "1 to Gray Ogre, 2 to defending player");
    assert_eq!(s.life(1), life_before - 2);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// CR 702.2 — Any nonzero deathtouch damage is lethal to a creature.
#[test]
fn cr_702_deathtouch_one_damage_is_lethal() {
    let mut s = Scenario::new(
        deck_of("Forest", "Craw Wurm"),
        deck_of("Swamp", "Typhoid Rats"),
        70214,
    );
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let _rats = s.force_permanent_on_battlefield(1, "Typhoid Rats");
    clear_summoning_sickness(&mut s, wurm);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();

    assert!(
        s.battlefield_permanents_named(0, "Craw Wurm").is_empty(),
        "deathtouch damage should destroy the wurm"
    );
}

/// Negative: without deathtouch, 1 damage doesn't kill large creatures.
#[test]
fn cr_702_deathtouch_negative_normal_one_damage_not_lethal() {
    let mut s = Scenario::new(
        deck_of("Forest", "Craw Wurm"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70215,
    );
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, wurm);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();

    assert!(!s.battlefield_permanents_named(0, "Craw Wurm").is_empty());
}

/// CR 702.15 — Lifelink causes its controller to gain life with damage dealt.
#[test]
fn cr_702_lifelink_gains_life_on_damage() {
    let mut s = Scenario::new(
        deck_of("Plains", "Healer's Hawk"),
        deck(&[("Mountain", 40)]),
        70216,
    );
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    clear_summoning_sickness(&mut s, hawk);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::CombatDamage);

    assert_eq!(s.life(0), 21);
    assert_eq!(s.life(1), 19);
}

/// Negative: non-lifelink damage doesn't gain life.
#[test]
fn cr_702_lifelink_negative_no_life_gain_without_lifelink() {
    let mut s = Scenario::new(
        deck_of("Island", "Wind Drake"),
        deck(&[("Mountain", 40)]),
        70217,
    );
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    clear_summoning_sickness(&mut s, drake);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::CombatDamage);

    assert_eq!(s.life(0), 20);
    assert_eq!(s.life(1), 18);
}

/// CR 702.111 + 509.1b — Menace attacker can't be blocked by exactly one creature.
#[test]
fn cr_702_menace_single_block_is_not_offered() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Boggart Brute"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70218,
    );
    let brute = s.force_permanent_on_battlefield(0, "Boggart Brute");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, brute);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(s.action_space().actions.iter().all(|a| matches!(
        a,
        managym::agent::action::Action::DeclareBlocker { attacker: None, .. }
    )));
    s.decline_block();

    let combat = s.game().state.combat.as_ref().expect("combat should exist");
    let attacker = combat.attackers().next().expect("attacker should exist");
    let blockers = combat
        .attacker_to_blockers
        .get(&attacker)
        .expect("blockers should exist");
    assert!(blockers.is_empty());
}

/// Menace is satisfied by two or more blockers.
#[test]
fn cr_702_menace_two_blockers_is_legal() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Boggart Brute"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70219,
    );
    let brute = s.force_permanent_on_battlefield(0, "Boggart Brute");
    let _elf_one = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let _elf_two = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, brute);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();

    let combat = s.game().state.combat.as_ref().expect("combat should exist");
    let attacker = combat.attackers().next().expect("attacker should exist");
    let blockers = combat
        .attacker_to_blockers
        .get(&attacker)
        .expect("blockers should exist");
    assert_eq!(blockers.len(), 2);
}

/// CR 702.7 — First strike damage is dealt before normal combat damage.
#[test]
fn cr_702_first_strike_kills_before_normal_damage() {
    let mut s = Scenario::new(
        deck_of("Plains", "Youthful Knight"),
        deck_of("Mountain", "Gray Ogre"),
        70220,
    );
    let knight = s.force_permanent_on_battlefield(0, "Youthful Knight");
    let _ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, knight);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();

    assert!(!s
        .battlefield_permanents_named(0, "Youthful Knight")
        .is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

#[test]
fn cr_702_7b_first_strike_blocker_kills_before_attacker_deals_damage() {
    let mut s = combat_priority_setup(&["Gray Ogre", "Youthful Knight"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blocker = s.force_permanent_on_battlefield(1, "Youthful Knight");
    let attacker_card = card_of(&s, attacker);
    let blocker_card = card_of(&s, blocker);
    clear_summoning_sickness(&mut s, attacker);

    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(zone_of(&s, attacker_card), Some(ZoneType::Graveyard));
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(zone_of(&s, blocker_card), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, blocker).damage, 0);
}

#[test]
fn cr_702_7c_gaining_first_strike_after_first_damage_step_keeps_regular_damage() {
    let mut s = combat_priority_setup(&["Youthful Knight", "Gray Ogre"]);
    let knight = s.force_permanent_on_battlefield(0, "Youthful Knight");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, knight);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[knight, ogre]);
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 18);

    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
    );
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 16);
}

#[test]
fn cr_702_7c_losing_first_strike_after_first_damage_step_skips_regular_damage() {
    let (mut s, knight) = unblocked_strike_combat("Youthful Knight");
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 18);

    until_end_of_turn(
        &mut s,
        knight,
        Modification::LoseKeywords(Keywords::of(&[Keyword::FirstStrike])),
    );
    assert!(!keywords(&s, knight).has(Keyword::FirstStrike));
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 18);
}

#[test]
fn cr_702_4d_gaining_double_strike_after_first_strike_allows_regular_damage() {
    let (mut s, knight) = unblocked_strike_combat("Youthful Knight");
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 18);

    until_end_of_turn(
        &mut s,
        knight,
        Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
    );
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 16);
}

#[test]
fn cr_702_4c_losing_double_strike_before_regular_damage_skips_it() {
    let (mut s, ace) = unblocked_strike_combat("Fencing Ace");
    s.advance_to_step(StepKind::CombatDamage);
    s.assert_life(1, 19);

    until_end_of_turn(
        &mut s,
        ace,
        Modification::LoseKeywords(Keywords::of(&[Keyword::DoubleStrike])),
    );
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 19);
}

fn unblocked_strike_combat(name: &str) -> (Scenario, PermanentId) {
    let mut s = combat_priority_setup(&[name]);
    let attacker = s.force_permanent_on_battlefield(0, name);
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();
    (s, attacker)
}

/// Negative: without first strike, creatures deal combat damage simultaneously.
#[test]
fn cr_702_first_strike_negative_normal_combat_is_simultaneous() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        70221,
    );
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let _blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.pass_priority();
    s.pass_priority();

    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// CR 702.4 — Double strike deals damage in both combat damage steps.
#[test]
fn cr_702_double_strike_deals_damage_twice() {
    let mut s = Scenario::new(
        deck_of("Plains", "Fencing Ace"),
        deck(&[("Mountain", 40)]),
        70222,
    );
    let ace = s.force_permanent_on_battlefield(0, "Fencing Ace");
    clear_summoning_sickness(&mut s, ace);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    let life_before = s.life(1);
    s.advance_to_active_step(0, StepKind::CombatDamage);

    assert_eq!(s.life(1), life_before - 1);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(1), life_before - 2);
}

/// Interaction: double strike + trample can deal player damage in second sub-step.
#[test]
fn cr_702_double_strike_with_trample_interaction() {
    let mut s = Scenario::new(
        deck_of("Plains", "Fencing Ace"),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70223,
    );
    let ace = s.force_permanent_on_battlefield(0, "Fencing Ace");
    let _elf = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, ace);
    let ace_card = s.game().state.permanents[ace]
        .as_ref()
        .expect("ace should exist")
        .object;
    s.game_mut().state[ace_card]
        .keywords
        .insert(Keyword::Trample);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    let life_before = s.life(1);
    s.advance_to_active_step(0, StepKind::CombatDamage);

    assert_eq!(s.life(1), life_before);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(1), life_before - 1);
}

/// Regression: multi-blocker assignment uses total attacker power, not full power per blocker.
#[test]
fn cr_702_regression_multi_blocker_damage_is_split_not_duplicated() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        70224,
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let _ogre_one = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let _ogre_two = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();
    // The attacker assigns its 2 damage among the blockers in declaration
    // order; all 2 to the first leaves nothing for the second.
    pass_until(&mut s, ActionSpaceKind::Modal);
    let labels = offer_labels(&s);
    assert!(
        labels.iter().any(|label| label.contains("2 to Gray Ogre")),
        "{labels:?}"
    );
    command(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 2, .. })
    });
    s.advance_to_active_step(0, StepKind::EndOfCombat);

    let surviving_ogres = s.battlefield_permanents_named(1, "Gray Ogre").len();
    assert_eq!(surviving_ogres, 1);
}

/// Sanity: deathtouch-enabled creature should still be castable/attackable via normal priority.
#[test]
fn cr_702_deathtouch_card_still_uses_normal_actions() {
    let mut s = Scenario::new(
        deck_of("Swamp", "Typhoid Rats"),
        deck(&[("Mountain", 40)]),
        70225,
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Swamp");
    s.force_card_in_hand(0, "Typhoid Rats");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
}

/// Player 1's Weaponize the Monsters (with a Gray Ogre to sacrifice) faces
/// player 0's Waterfall Aerialist, which has ward {2}.
fn ward_ability_setup(seed: u64) -> (Scenario, PermanentId) {
    let both = deck(&[
        ("Island", 20),
        ("Waterfall Aerialist", 8),
        ("Weaponize the Monsters", 8),
        ("Gray Ogre", 8),
    ]);
    let mut s = Scenario::new(both.clone(), both, seed);
    let aerialist = s.force_permanent_on_battlefield(0, "Waterfall Aerialist");
    s.force_permanent_on_battlefield(1, "Weaponize the Monsters");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.advance_to_active_step(1, StepKind::Main);
    (s, aerialist)
}

fn activate_weaponize_at(s: &mut Scenario, player: usize, victim: PermanentId, mana: &str) {
    let weapon = s.battlefield_permanents_named(player, "Weaponize the Monsters")[0];
    let ogre = s.battlefield_permanents_named(player, "Gray Ogre")[0];
    s.set_player_mana_pool(player, mana);
    activate_first(s, weapon);
    assert!(s.choose_target(Target::Permanent(victim)));
    select_card(s, card_of(s, ogre));
}

/// CR 702.21a — ward triggers for an opponent's activated ability too, and
/// declining its payment counters the ability.
#[test]
fn cr_702_ward_counters_an_opponents_activated_ability_unless_paid() {
    let (mut s, aerialist) = ward_ability_setup(70221);
    activate_weaponize_at(&mut s, 1, aerialist, "2");
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "ward above the ability"
    );
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "the ability was countered"
    );
    assert_eq!(permanent(&s, aerialist).damage, 0);
}

#[test]
fn cr_702_ward_paid_lets_the_ability_resolve() {
    let (mut s, aerialist) = ward_ability_setup(70222);
    activate_weaponize_at(&mut s, 1, aerialist, "4");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    s.pass_priority();
    s.pass_priority();
    assert!(
        s.game().state.permanents[aerialist].is_none(),
        "2 damage kills it"
    );
}

/// CR 702.21a — a triggered ability an opponent controls is also an ability.
#[test]
fn cr_702_ward_counters_an_opponents_triggered_ability() {
    let (mut s, aerialist) = ward_ability_setup(70223);
    let ogre = find_owned_card_off_battlefield(&s, 1, "Gray Ogre");
    inject_ability(
        &mut s,
        ogre,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
                per: managym::state::ability::Per::Object,
            },
            program: vec![Effect::deal_damage(
                2,
                ObjectSelector::Target(TargetSpec::creature()),
            )]
            .into(),
        },
    );
    move_card(&mut s, ogre, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(aerialist)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(permanent(&s, aerialist).damage, 0);
}

/// CR 702.21a — only opponents' abilities trigger ward.
#[test]
fn cr_702_ward_ignores_its_controllers_own_ability() {
    let both = deck(&[
        ("Island", 20),
        ("Waterfall Aerialist", 8),
        ("Weaponize the Monsters", 8),
        ("Gray Ogre", 8),
    ]);
    let mut s = Scenario::new(both.clone(), both, 70224);
    let aerialist = s.force_permanent_on_battlefield(0, "Waterfall Aerialist");
    s.force_permanent_on_battlefield(0, "Weaponize the Monsters");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    activate_weaponize_at(&mut s, 0, aerialist, "2");
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn cr_702_19b_trample_assigns_lethal_before_protection_prevents_damage() {
    use crate::support::play::{attack_with, choose_mode};
    use managym::state::{
        card::{SourceQuality, StaticAbility},
        effect::Modification,
        mana::Color,
    };

    let mut s = five_color_setup(&["Craw Wurm", "Gray Ogre"]);
    let attacker = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, blocker);
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::Protection(SourceQuality::Color(
            Color::Green,
        )));
    until_end_of_turn(
        &mut s,
        attacker,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let amounts: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .map(|action| match action {
            Action::ChooseMode { mode, .. } => *mode,
            _ => panic!("expected a damage amount"),
        })
        .collect();
    assert_eq!(amounts, [2, 3, 4, 5, 6]);
    for amount in amounts {
        let mut branch = s.clone();
        choose_mode(&mut branch, amount);
        assert_eq!(permanent(&branch, blocker).damage, 0);
        branch.assert_life(1, 20 - (6 - amount as i32));
    }
}

#[test]
fn cr_702_24a_cumulative_upkeep_pays_each_hybrid_age_counter() {
    use crate::support::{inspect::counters_of, play::choose};
    use managym::state::{
        ability::{Actor, TurnStep},
        mana::ManaCost,
        permanent::CounterKind,
    };
    for mana in ["WWW", "WWU", "WUU", "UUU"] {
        let mut s = five_color_setup(&["Gray Ogre"]);
        let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = card_of(&s, creature);
        inject_ability(
            &mut s,
            card,
            Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::Age, 1),
                    Effect::CumulativeUpkeep {
                        each: ManaCost::parse("{W/U}"),
                    },
                ]
                .into(),
            },
        );
        set_counters(&mut s, creature, CounterKind::Age, 2);
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        s.set_player_mana_pool(0, mana);
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert_eq!(counters_of(&s, creature, CounterKind::Age), 3);
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
        crate::support::play::settle(&mut s);
        assert!(s.game().state.permanents[creature].is_some());
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

fn two_creatures_and_a_phased_out_creature() -> (Scenario, [PermanentId; 3]) {
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
    let creatures = [(); 3].map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"));
    let affected = s.game().affected_permanent(creatures[2]).unwrap();
    s.game_mut().phase_out(None, PlayerId(0), [affected]);
    assert!(s.game().is_phased_out(creatures[2]));
    (s, creatures)
}

/// Bounded phase-out requests still route through `Game::phase_out`: they stay
/// phased out past cleanup and other players' turns, phasing in only at the
/// permanent's controller's untap step (CR 702.26a).
#[test]
fn cr_702_26_bounded_phase_out_request_phases_in_at_controllers_untap_step() {
    use managym::state::effect::{EffectDuration, Modification};
    for duration in [
        EffectDuration::EndOfTurn,
        EffectDuration::UntilYourNextTurn,
        EffectDuration::ControllersNextUntapStep,
        EffectDuration::WhileYouControlSource,
        EffectDuration::WhileSourceOnBattlefield,
        EffectDuration::UntilSourceCastFromExile,
    ] {
        let (mut s, creatures) = two_creatures_and_a_phased_out_creature();
        let ogre = creatures[0];
        let affected = s.game().affected_permanent(ogre).unwrap();
        s.game_mut().apply_continuous(
            None,
            PlayerId(1),
            [affected],
            Modification::PhasedOut,
            duration,
        );
        assert!(
            s.game().is_phased_out(ogre),
            "{duration:?} should still phase the permanent out"
        );
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert!(
            s.game().is_phased_out(ogre),
            "{duration:?} must not expire before the permanent's controller's untap step"
        );
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(
            !s.game().is_phased_out(ogre),
            "{duration:?} must phase in at the permanent's controller's untap step"
        );
    }
}

/// CR 702.26g: a permanent phasing out takes its Aura and Equipment along; all
/// of them phase in together at the controller's untap step (CR 702.26a).
#[test]
fn cr_702_26g_phasing_out_takes_attachments_along_and_they_phase_in_together() {
    let (mut s, [ogre, aura, axe]) = crate::rules::cr_704_sba::enchanted_and_equipped_ogre();
    let affected = s.game().affected_permanent(ogre).unwrap();
    s.game_mut().phase_out(None, PlayerId(0), [affected]);
    for id in [ogre, aura, axe] {
        assert!(s.game().is_phased_out(id));
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    for id in [ogre, aura, axe] {
        assert!(!s.game().is_phased_out(id));
    }
}

#[test]
fn cr_702_26b_phased_out_creature_is_omitted_from_draw_count() {
    use crate::support::play::{cast_card, resolve_top, spend_colorless};
    use managym::state::predicate::CardPredicate;
    let (mut s, _) = two_creatures_and_a_phased_out_creature();
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::draw_cards(
        ObjectSelector::each_you_control(CardPredicate::creature()).count(),
    )];
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

#[test]
fn cr_702_26b_destroy_all_leaves_the_phased_out_creature() {
    use crate::support::{
        inspect::zone_of,
        play::{cast, resolve_top, spend_colorless},
    };
    let (mut s, creatures) = two_creatures_and_a_phased_out_creature();
    let [first, second, phased_out] = creatures.map(|id| card_of(&s, id));
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    for destroyed in [first, second] {
        assert_eq!(zone_of(&s, destroyed), Some(ZoneType::Graveyard));
    }
    assert_eq!(zone_of(&s, phased_out), Some(ZoneType::Battlefield));
}

#[test]
fn cr_702_16c_d_gaining_protection_sheds_matching_aura_and_equipment() {
    use crate::support::{
        inspect::permanent_of,
        play::{activate, cast_card, settle},
    };
    use managym::state::{
        card::{ActivatedAbilityDefinition, SourceQuality, StaticAbility},
        mana::{Color, ManaCost},
    };

    let mut s =
        response_priority_setup(&["Gray Ogre", "Wind Drake", "Pacifism", "Dwarven Shortsword"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Wind Drake");
    let host = card_of(&s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Dwarven Shortsword");
    let sword_object = card_of(&s, sword);
    let aura = move_to_hand(&mut s, "Pacifism");
    let red = Some([Color::Red].into());
    s.game_mut().state[sword_object].color_override = red.clone();
    s.game_mut().state[aura].color_override = red;
    s.game_mut().state[host].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{R}"),
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::GrantStatic(Box::new(StaticAbility::Protection(SourceQuality::Color(
                Color::Red,
            )))),
        )],
        ..Default::default()
    }];

    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let enchanted = permanent_of(&s, aura).unwrap();
    for attachment in [sword, enchanted] {
        assert_eq!(permanent(&s, attachment).attached_object(), Some(host));
    }

    activate(&mut s, ogre, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, sword_object), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, sword).attached_object(), None);
}

#[test]
fn cr_702_11c_player_hexproof_checks_the_abilitys_controller() {
    use crate::support::{
        game::move_from_library,
        inspect::{card_of, offered_targets, zone_of},
        play::{activate, settle},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetSpec},
        card::ActivatedAbilityDefinition,
    };

    for protected in [0, 1] {
        let mut s = response_priority_setup(&["Crystal Barricade", "Gray Ogre", "Bear Cub"]);
        s.force_permanent_on_battlefield(protected, "Crystal Barricade");
        let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let source_object = card_of(&s, source);
        let hand_card = move_from_library(&mut s, protected, "Bear Cub", ZoneType::Hand);
        // Use the targeting and discard of the planeswalker's loyalty ability.
        s.game_mut().state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
            effects: vec![Effect::Discard {
                what: ObjectSelector::Target(TargetSpec::player()),
                count: 1.into(),
            }],
            ..Default::default()
        }];
        activate(&mut s, source, 0);
        if protected == 0 {
            let own = Target::Player(PlayerId(0));
            assert!(offered_targets(&s).contains(&own));
            assert!(s.choose_target(own));
        }
        let [ability] = s.game().state.stack_objects.as_slice() else {
            panic!("expected the activated discard ability");
        };
        assert_eq!(ability.targets(), [Target::Player(PlayerId(0))]);
        settle(&mut s);
        assert_eq!(
            zone_of(&s, hand_card),
            Some(if protected == 0 {
                ZoneType::Graveyard
            } else {
                ZoneType::Hand
            })
        );
    }
}
