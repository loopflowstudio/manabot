//! Tests for cards filed in `src/ptk.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup},
    inspect::offered_targets,
    play::{activate, cast, choose, offers_ability, settle, target_opponent},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::{PhaseKind, StepKind},
    state::{
        ability::Actor,
        card::{ReplacementEffect, Skipped},
        effect::Modification,
        game_object::{PlayerId, Target},
    },
};

/// Diaochan's controller chooses the first target and the opponent the
/// second (here the controller's own creature, though Diaochan itself is
/// offered); both are destroyed. It is
/// offered only on its controller's turn before attackers are declared.
#[test]
fn diaochan_destroys_a_creature_of_each_players_choice() {
    let mut s = five_color_setup(&["Diaochan, Artful Beauty", "Gray Ogre"]);
    let diaochan = s.force_permanent_on_battlefield(0, "Diaochan, Artful Beauty");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, diaochan);
    activate(&mut s, diaochan, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.choose_target(Target::Permanent(theirs)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(
        s.action_space().player,
        Some(PlayerId(1)),
        "the opponent chooses the second target"
    );
    assert!(
        offered_targets(&s).contains(&Target::Permanent(diaochan)),
        "the opponent may choose Diaochan itself"
    );
    assert!(s.choose_target(Target::Permanent(mine)));
    settle(&mut s);
    assert!(s.game().state.permanents[mine].is_none());
    assert!(s.game().state.permanents[theirs].is_none());

    s.game_mut().state.permanents[diaochan]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(!offers_ability(&mut s, diaochan, 0), "after attackers");
}

/// CR 115.3: each "target" is chosen independently and neither clause says
/// "another", so either player may choose Diaochan itself, even both of them
/// when she is the only creature.
#[test]
fn diaochan_allows_opponent_or_sole_source_to_choose_diaochan() {
    let mut s = five_color_setup(&["Diaochan, Artful Beauty", "Gray Ogre", "Hill Giant"]);
    let diaochan = s.force_permanent_on_battlefield(0, "Diaochan, Artful Beauty");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, diaochan);
    activate(&mut s, diaochan, 0);
    assert!(s.choose_target(Target::Permanent(theirs)));
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s.choose_target(Target::Permanent(diaochan)));
    settle(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(s.game().state.permanents[diaochan].is_none());
    assert!(s.game().state.permanents[giant].is_some());

    let mut s = five_color_setup(&["Diaochan, Artful Beauty"]);
    let diaochan = s.force_permanent_on_battlefield(0, "Diaochan, Artful Beauty");
    clear_summoning_sickness(&mut s, diaochan);
    assert!(
        offers_ability(&mut s, diaochan, 0),
        "alone on the battlefield"
    );
    activate(&mut s, diaochan, 0);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.choose_target(Target::Permanent(diaochan)));
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s.choose_target(Target::Permanent(diaochan)));
    settle(&mut s);
    assert!(s.game().state.permanents[diaochan].is_none());
}

/// The opponent's whole next turn has no combat phase; the record then ends,
/// so the turn after it has combat again.
#[test]
fn empty_city_ruse_skips_the_opponents_next_combat_phases() {
    let mut s = five_color_setup(&["Empty City Ruse"]);
    cast(&mut s, "Empty City Ruse");
    target_opponent(&mut s);
    settle(&mut s);
    let skips = |s: &crate::support::game::Scenario| {
        s.game().player_effects(PlayerId(1)).any(|effect| {
            effect.modification
                == Modification::replacement(ReplacementEffect::Skip {
                    who: Actor::You,
                    what: Skipped::CombatPhases,
                })
        })
    };
    assert!(skips(&s));
    s.advance_to_active_step(1, StepKind::Upkeep);
    let mut phases = Vec::new();
    while s.active_player() == 1 {
        phases.push(s.current_phase());
        s.advance_default_action();
    }
    assert!(phases.contains(&PhaseKind::PostcombatMain));
    assert!(!phases.contains(&PhaseKind::Combat));
    assert!(!skips(&s));
    s.advance_to_active_step(1, StepKind::BeginningOfCombat);
}

/// Every creature able to block the targeted attacker blocks it, even with
/// another attacker to block instead; declining is not offered.
#[test]
fn taunting_challenge_makes_every_able_creature_block_its_target() {
    let mut s = five_color_setup(&["Taunting Challenge", "Hill Giant", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blockers = [
        s.force_permanent_on_battlefield(1, "Hill Giant"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
    ];
    for id in [giant, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    cast(&mut s, "Taunting Challenge");
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |action| {
            matches!(
                action,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        assert!(s.action_space().actions.iter().all(|action| matches!(
            action,
            Action::DeclareBlocker { attacker: Some(attacker), .. } if *attacker == giant
        )));
        s.step_action(0);
    }
    let combat = s.game().state.combat.as_ref().unwrap();
    let mut blocked = combat.attacker_to_blockers[&giant].clone();
    blocked.sort();
    assert_eq!(blocked, blockers);
    assert!(combat.attacker_to_blockers[&ogre].is_empty());
}

/// Corrupt Court Official's enter trigger targets an opponent, who chooses
/// the card to discard.
#[test]
fn corrupt_court_official_makes_the_opponent_discard_a_card_of_their_choice() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::zone_of,
        play::{enter_until_target, pass_until, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Corrupt Court Official", "Plains", "Gray Ogre"]);
    let plains = force_new_card_in_hand(&mut s, 1, "Plains");
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    enter_until_target(&mut s, "Corrupt Court Official");
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, plains), Some(ZoneType::Hand));
}

#[test]
fn diaochan_is_not_offered_at_the_beginning_of_an_additional_combat() {
    use crate::support::play::{attack_with, spend_colorless};
    let mut s = five_color_setup(&["Diaochan, Artful Beauty", "Genji Glove", "Gray Ogre"]);
    let diaochan = s.force_permanent_on_battlefield(0, "Diaochan, Artful Beauty");
    let glove = s.force_permanent_on_battlefield(0, "Genji Glove");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [diaochan, ogre] {
        clear_summoning_sickness(&mut s, id);
    }
    activate(&mut s, glove, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(offers_ability(&mut s, diaochan, 0));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(s.game().state.turn.history[0].combat_phases, 2);
    assert!(!offers_ability(&mut s, diaochan, 0));
}
