//! Dark Ascension through ordinary combat and spell resolution.
use crate::support::game::{
    clear_summoning_sickness, five_color_setup, move_card, until_end_of_turn,
};
use crate::support::inspect::{card_of, hand};
use crate::support::play::{attack_with, cast, command, pass_until, resolve_top, settle};
use managym::agent::action::{Action, ActionSpaceKind};
use managym::agent::observation::Observation;
use managym::agent::observation_encoder::ObservationEncoderConfig;
use managym::agent::observation_layout::{permanent, player};
use managym::agent::observation_rows::InputRows;
use managym::cards::tokens::{name_value, TokenKind};
use managym::flow::turn::StepKind;
use managym::state::card::ReplacementEffect;
use managym::state::card::{Keyword, Keywords};
use managym::state::effect::Modification;
use managym::state::game_object::PlayerId;
use managym::state::player::DecklistDisclosure;
use managym::state::zone::ZoneType;

#[test]
fn predator_ooze_grows_on_attack_and_when_its_surviving_blocker_dies() {
    let mut s = five_color_setup(&["Predator Ooze", "Hill Giant", "Fumigate"]);
    let ooze = s.force_permanent_on_battlefield(0, "Predator Ooze");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, ooze);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ooze);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    assert_eq!(s.game().characteristics(ooze).pt(), (2, 2));
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);
    s.set_player_mana_pool(0, "3WW");
    cast(&mut s, "Fumigate");
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(s.game().characteristics(ooze).pt(), (3, 3));
    s.assert_life(0, 21);
}

#[test]
fn drogskol_reaver_draws_once_in_each_damage_step() {
    let mut s = five_color_setup(&["Drogskol Reaver"]);
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    let reaver = s.force_permanent_on_battlefield(0, "Drogskol Reaver");
    clear_summoning_sickness(&mut s, reaver);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let opening_hand = hand(&s, 0).len();
    attack_with(&mut s, reaver);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    for hit in 1..=2 {
        assert_eq!(s.current_step(), StepKind::CombatDamage);
        let id = s.game().state.permanents[reaver].as_ref().unwrap().id.0 as i32;
        let expected_step = if hit == 1 {
            StepKind::FirstStrikeCombatDamage
        } else {
            StepKind::CombatDamage
        };
        for seat in 0..2 {
            let obs = Observation::for_player(s.game(), PlayerId(seat));
            assert_eq!(obs.turn.step, expected_step);
            assert!(obs
                .opponent_cards
                .iter()
                .all(|card| card.zone != ZoneType::Hand));
            let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
            let player_row = encoded.row("agent_player", 0);
            assert_eq!(player_row[player::STEP_COMBAT_DAMAGE], 1.0);
            assert_eq!(
                player_row[player::STEP_FIRST_STRIKE_COMBAT_DAMAGE],
                f32::from(hit == 1)
            );
            let (permanents, table) = if seat == 0 {
                (&obs.agent_permanents, "agent_permanents")
            } else {
                (&obs.opponent_permanents, "opponent_permanents")
            };
            let row = permanents.iter().position(|p| p.id == id).unwrap();
            assert!(permanents[row].first_strike_participant);
            assert_eq!(
                encoded.row(table, row)[permanent::FIRST_STRIKE_PARTICIPANT],
                1.0
            );
        }
        assert_eq!(s.life(0), 20 + 3 * hit);
        assert_eq!(s.life(1), 20 - 3 * hit);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        assert_eq!(hand(&s, 0).len(), opening_hand + hit as usize - 1);
        resolve_top(&mut s);
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!(hand(&s, 0).len(), opening_hand + hit as usize);
        if hit == 1 {
            let (mut removed, _) = command(&mut s, |a| matches!(a, Action::PassPriority { .. }));
            let projected =
                |game: &managym::flow::game::Game| Observation::for_player(game, PlayerId(0));
            assert_eq!(projected(s.game()), projected(removed.game()));
            let mut changed = removed.clone();
            until_end_of_turn(&mut changed, reaver, Modification::LoseAllAbilities);
            changed.pass_priority();
            let second = projected(changed.game());
            assert_eq!(second.turn.step, StepKind::CombatDamage);
            let participant = second.agent_permanents.iter().find(|p| p.id == id).unwrap();
            assert!(participant.first_strike_participant);
            assert!(!participant.keywords.has(Keyword::DoubleStrike));
            assert_eq!(changed.life(1), 17);
            let object = card_of(&removed, reaver);
            move_card(&mut removed, object, ZoneType::Graveyard);
            removed.advance_to_active_step(0, StepKind::EndOfCombat);
            assert_eq!((removed.life(0), removed.life(1)), (23, 17));
            assert_eq!(hand(&removed, 0).len(), opening_hand + 1);
        } else {
            s.pass_priority();
        }
        s.pass_priority();
    }
    assert_eq!(s.current_step(), StepKind::EndOfCombat);
}

#[test]
fn drogskol_reaver_draws_for_each_lifelink_source_not_each_damage_recipient() {
    use crate::support::{
        game::combat_priority_setup,
        play::{attack_with_group, choose},
    };

    for trample in [false, true] {
        let mut s = combat_priority_setup(&["Drogskol Reaver", "Healer's Hawk"]);
        let reaver = s.force_permanent_on_battlefield(0, "Drogskol Reaver");
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        let hawk_blocker = s.force_permanent_on_battlefield(1, "Healer's Hawk");
        for id in [reaver, hawk] {
            clear_summoning_sickness(&mut s, id);
        }
        if trample {
            until_end_of_turn(
                &mut s,
                reaver,
                Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
            );
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let before = hand(&s, 0).len();
        attack_with_group(&mut s, &[reaver, hawk]);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        choose(&mut s, |a| {
            matches!(a, Action::DeclareBlocker {
            blocker, attacker: Some(attacker), ..
        } if *blocker == hawk_blocker && *attacker == reaver)
        });
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        assert_eq!(hand(&s, 0).len(), before + if trample { 3 } else { 2 });
        s.assert_life(0, if trample { 27 } else { 24 });
        s.assert_life(1, if trample { 14 } else { 19 });
    }
}

#[test]
fn drogskol_reaver_draws_once_for_one_gain_of_any_size() {
    use crate::support::play::play_and_settle;
    let mut s = five_color_setup(&["Drogskol Reaver", "Dazzling Angel", "Gray Ogre", "Fumigate"]);
    let reaver = s.force_permanent_on_battlefield(0, "Drogskol Reaver");
    until_end_of_turn(
        &mut s,
        reaver,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    s.force_permanent_on_battlefield(0, "Dazzling Angel");
    let before = hand(&s, 0).len();
    play_and_settle(&mut s, "Gray Ogre");
    s.assert_life(0, 21);
    assert_eq!(hand(&s, 0).len(), before + 1);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    s.set_player_mana_pool(0, "3WW");
    cast(&mut s, "Fumigate");
    settle(&mut s);
    s.assert_life(0, 25);
    assert_eq!(hand(&s, 0).len(), before + 2);
}

#[test]
fn first_strike_assignment_names_the_next_step_and_participant_in_learning_tokens() {
    let mut s = five_color_setup(&["Drogskol Reaver", "Healer's Hawk"]);
    let reaver = s.force_permanent_on_battlefield(0, "Drogskol Reaver");
    s.force_permanent_on_battlefield(1, "Healer's Hawk");
    clear_summoning_sickness(&mut s, reaver);
    until_end_of_turn(
        &mut s,
        reaver,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, reaver);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    pass_until(&mut s, ActionSpaceKind::Modal);
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let frame = obs.continuation.last().unwrap();
    let label = |name| (TokenKind::Text as u16, name_value(name));
    assert!(frame
        .effect_execution
        .windows(2)
        .any(|pair| pair == [label("another damage step"), (TokenKind::Boolean as u16, 1)]));
    let source = frame
        .effect_execution
        .windows(2)
        .find(|pair| pair[0] == label("combat damage source"))
        .unwrap()[1];
    assert!(frame
        .effect_execution
        .windows(2)
        .any(|pair| pair == [label("first-strike participant"), source]));
}

#[test]
fn cr_202_3b_huntmaster_retains_mana_value_on_its_back_face() {
    use crate::support::{
        inspect::{observed, offered_targets, permanent_of},
        play::{cast_only, enter_and_settle, target_opponent},
    };
    use managym::agent::observation_layout::turn_state;
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[
        "Huntmaster of the Fells",
        "Hill Giant",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let huntmaster = enter_and_settle(&mut s, "Huntmaster of the Fells");
    let source = permanent_of(&s, huntmaster).unwrap();
    assert_eq!(observed(&s, source).mana_value(), 4);
    assert_eq!(s.battlefield_permanents_named(0, "Wolf Token").len(), 1);
    s.assert_life(0, 22);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.game().state[huntmaster].name, "Ravager of the Fells");
    assert_eq!(observed(&s, source).mana_value(), 4);
    assert_eq!(offered_targets(&s), [Target::Player(PlayerId(1))]);
    target_opponent(&mut s);
    assert_eq!(offered_targets(&s), [Target::Permanent(giant)]);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    s.assert_life(1, 18);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);

    s.advance_to_active_step(0, StepKind::Main);
    let mut split_casts = s.clone();
    split_casts.set_player_mana_pool(0, "2R");
    cast(&mut split_casts, "Gray Ogre");
    settle(&mut split_casts);
    split_casts.force_card_in_hand(1, "Lightning Bolt");
    split_casts.set_player_mana_pool(1, "R");
    split_casts.pass_priority();
    cast_only(&mut split_casts);
    assert!(split_casts.choose_target(Target::Player(PlayerId(0))));
    settle(&mut split_casts);
    split_casts.advance_to_active_step(1, StepKind::Upkeep);
    let casts = &split_casts
        .game()
        .state
        .turn
        .casts
        .previous
        .as_ref()
        .unwrap()
        .casts;
    assert_eq!(casts.each_ref().map(Vec::len), [1, 1]);
    settle(&mut split_casts);
    assert_eq!(
        split_casts.game().state[huntmaster].name,
        "Ravager of the Fells"
    );

    for _ in 0..2 {
        s.set_player_mana_pool(0, "2R");
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    let obs = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(obs.agent.spells_cast_last_turn, 0);
    assert_eq!(obs.opponent.spells_cast_last_turn, 2);
    assert_eq!(obs.opponent.spells_cast, 0);
    assert_eq!(obs.turn.last_turn_player_id, Some(obs.opponent.id));
    let rows = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    assert_eq!(
        rows.row("player_turn_state", 0)[turn_state::SPELLS_CAST_LAST_TURN],
        0.0
    );
    assert_eq!(
        rows.row("player_turn_state", 1)[turn_state::SPELLS_CAST_LAST_TURN],
        2.0
    );
    assert_eq!(
        rows.row("player_turn_state", 1)[turn_state::WAS_ACTIVE_LAST_TURN],
        1.0
    );
    settle(&mut s);
    assert_eq!(s.game().state[huntmaster].name, "Huntmaster of the Fells");
    assert_eq!(s.battlefield_permanents_named(0, "Wolf Token").len(), 2);
    s.assert_life(0, 24);
}

#[test]
fn cr_707_8a_afflicted_deserter_token_copies_both_faces_and_orientation() {
    use crate::support::{
        inspect::offered_targets,
        play::{choose_mode, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[
        "Afflicted Deserter",
        "Rite of Replication",
        "Rusted Sentinel",
    ]);
    let deserter = s.force_permanent_on_battlefield(0, "Afflicted Deserter");
    let sentinel = s.force_permanent_on_battlefield(1, "Rusted Sentinel");
    let sentinel_object = card_of(&s, sentinel);

    let mut front = s.clone();
    front.set_player_mana_pool(0, "2UU");
    cast(&mut front, "Rite of Replication");
    assert!(front.choose_target(Target::Permanent(deserter)));
    spend_colorless(&mut front);
    settle(&mut front);
    let front_token = front
        .battlefield_permanents_named(0, "Afflicted Deserter")
        .into_iter()
        .find(|&id| id != deserter)
        .unwrap();
    let front_object = card_of(&front, front_token);
    assert!(!front.game().state[front_object].is_transformed());

    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), [Target::Permanent(sentinel)]);
    assert!(s.choose_target(Target::Permanent(sentinel)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    let mut declined = s.clone();
    choose_mode(&mut declined, 1);
    settle(&mut declined);
    declined.assert_life(1, 20);
    assert!(declined.game().state.permanents[sentinel].is_some());

    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(1, 17);
    let departed = s.game().state.zones.successor(sentinel_object).unwrap();
    assert_eq!(
        s.game().state.zones.zone_of(departed),
        Some(ZoneType::Graveyard)
    );

    s.advance_to_active_step(0, StepKind::Main);
    let other_artifact = s.force_permanent_on_battlefield(1, "Rusted Sentinel");
    s.set_player_mana_pool(0, "2UU");
    cast(&mut s, "Rite of Replication");
    assert!(s.choose_target(Target::Permanent(deserter)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.permanents[other_artifact].is_some());
    s.assert_life(1, 17);

    let token = s
        .battlefield_permanents_named(0, "Werewolf Ransacker")
        .into_iter()
        .find(|&id| id != deserter)
        .unwrap();
    let object = card_of(&s, token);
    assert!(!s.game().state[object].is_card());
    assert!(s.game().state[object].is_transformed());
    s.game_mut()
        .transform_permanent(token, managym::flow::zones::TransformCause::Instruction);
    assert_eq!(card_of(&s, token), object);
    assert_eq!(s.game().state[object].name, "Afflicted Deserter");
    s.game_mut()
        .transform_permanent(token, managym::flow::zones::TransformCause::Instruction);
    assert_eq!(s.game().state[object].name, "Werewolf Ransacker");
}

/// Thalia taxes every noncreature spell, its controller's included, and no
/// creature spell.
#[test]
fn thalia_taxes_noncreature_spells_of_both_players() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::play::castable;
    for thalias_controller in [0, 1] {
        let mut s =
            five_color_setup(&["Thalia, Guardian of Thraben", "Lightning Bolt", "Gray Ogre"]);
        s.force_permanent_on_battlefield(thalias_controller, "Thalia, Guardian of Thraben");
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        s.set_player_mana_pool(0, "R");
        assert!(!castable(&mut s, bolt), "{{R}} plus Thalia's {{1}}");
        s.set_player_mana_pool(0, "1R");
        assert!(castable(&mut s, bolt));
        s.set_player_mana_pool(0, "2R");
        assert!(castable(&mut s, ogre), "creature spells are untaxed");
        s.set_player_mana_pool(0, "1R");
        assert!(!castable(&mut s, ogre));
    }
}

/// Huntmaster cast on its controller's turn stays front face up through the
/// next upkeep, transforms one upkeep later (killing a 2/2), and transforms
/// back after its controller casts two spells.
#[test]
fn huntmaster_transforms_by_the_spells_cast_last_turn() {
    use crate::support::{
        inspect::offered_targets,
        play::{spend_colorless, target_opponent},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Huntmaster of the Fells", "Lightning Bolt", "Runeclaw Bear"]);
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let bear_card = card_of(&s, bear);
    let huntmaster = cast(&mut s, "Huntmaster of the Fells");
    spend_colorless(&mut s);
    settle(&mut s);
    let huntmaster = crate::support::inspect::now(&s, huntmaster);
    s.assert_life(0, 22);

    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().state[huntmaster].name, "Huntmaster of the Fells");

    s.advance_to_active_step(0, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.game().state[huntmaster].name, "Ravager of the Fells");
    target_opponent(&mut s);
    assert_eq!(offered_targets(&s), [Target::Permanent(bear)]);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    s.assert_life(1, 18);
    assert_eq!(
        s.game().state.zones.zone_of(bear_card),
        None,
        "the Bear left the battlefield"
    );

    s.advance_to_active_step(0, StepKind::Main);
    for _ in 0..2 {
        s.set_player_mana_pool(0, "R");
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        settle(&mut s);
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.game().state[huntmaster].name, "Huntmaster of the Fells");
    assert_eq!(s.battlefield_permanents_named(0, "Wolf Token").len(), 2);
    s.assert_life(0, 24);
    s.assert_life(1, 12);
}

/// Werewolf Ransacker destroys an artifact token, which is put into a
/// graveyard before it ceases to exist, so its controller takes 3 damage.
#[test]
fn werewolf_ransacker_damages_the_controller_of_a_destroyed_token() {
    use crate::support::play::{choose_mode, enter_and_settle};
    use managym::{
        flow::event::GameEvent,
        state::{game_object::Target, stack_object::StackObject},
    };

    let mut s = five_color_setup(&["Afflicted Deserter", "Pia, Determined Rebuilder"]);
    let deserter = s.force_permanent_on_battlefield(1, "Afflicted Deserter");
    enter_and_settle(&mut s, "Pia, Determined Rebuilder");
    let [thopter] = s.battlefield_permanents_named(0, "Thopter Token")[..] else {
        panic!("Pia made one Thopter");
    };
    let token = card_of(&s, thopter);

    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let deserter_card = card_of(&s, deserter);
    assert_eq!(s.game().state[deserter_card].name, "Werewolf Ransacker");
    assert!(s.choose_target(Target::Permanent(thopter)));
    let [StackObject::TriggeredAbility(trigger)] = s.game().state.stack_objects.as_slice() else {
        panic!("Ransacker's triggered ability is on the stack");
    };
    assert_eq!(trigger.answers.chosen, [Target::Permanent(thopter)]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert!(s.drain_events().iter().any(|event| matches!(
        event,
        GameEvent::CardMoved { departed: Some(id), to: ZoneType::Graveyard, .. } if *id == token
    )));
    assert!(s.game().state.permanents[thopter].is_none());
    s.assert_life(0, 17);
    s.assert_life(1, 20);
}

#[test]
fn werewolf_ransacker_does_not_damage_if_the_artifact_avoids_the_graveyard() {
    use crate::support::{inspect::zone_of, play::choose_mode};
    use managym::state::game_object::Target;

    for (replacement, mode, destination) in [
        (None, 1, ZoneType::Battlefield),
        (
            Some(Modification::AddKeywords(Keywords::of(&[
                Keyword::Indestructible,
            ]))),
            0,
            ZoneType::Battlefield,
        ),
        (
            Some(Modification::replacement(
                ReplacementEffect::exile_this_instead_of_dying(),
            )),
            0,
            ZoneType::Exile,
        ),
    ] {
        let mut s = five_color_setup(&["Afflicted Deserter", "Rusted Sentinel"]);
        s.force_permanent_on_battlefield(0, "Afflicted Deserter");
        let artifact = s.force_permanent_on_battlefield(1, "Rusted Sentinel");
        let object = card_of(&s, artifact);
        s.advance_to_active_step(1, StepKind::Upkeep);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(artifact)));
        if let Some(modification) = replacement {
            until_end_of_turn(&mut s, artifact, modification);
        }
        resolve_top(&mut s);
        choose_mode(&mut s, mode);
        settle(&mut s);
        assert_eq!(zone_of(&s, object), Some(destination));
        s.assert_life(1, 20);
    }
}

/// Two spells cast in one turn transform Werewolf Ransacker back at the next
/// upkeep.
#[test]
fn werewolf_ransacker_transforms_back_after_two_spells() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::play::{cast_card, choose_mode};
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Afflicted Deserter", "Rusted Sentinel", "Lightning Bolt"]);
    let deserter = s.force_permanent_on_battlefield(0, "Afflicted Deserter");
    let deserter_card = card_of(&s, deserter);
    let sentinel = s.force_permanent_on_battlefield(1, "Rusted Sentinel");

    s.advance_to_active_step(1, StepKind::Upkeep);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(sentinel)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(1, 17);

    s.advance_to_active_step(1, StepKind::Main);
    for _ in 0..2 {
        let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        s.set_player_mana_pool(1, "R");
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        settle(&mut s);
    }
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.game().state[deserter_card].name, "Afflicted Deserter");
    s.assert_life(0, 14);
}
