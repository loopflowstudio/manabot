//! Urza's Saga card behavior.
use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, set_counters},
    play::{attack_with, command, pass_until},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{game_object::PlayerId, permanent::CounterKind},
};

#[test]
fn fog_bank_blocks_a_lifelinker_in_both_replacement_orders() {
    let mut s = five_color_setup(&["Fog Bank", "Healer's Hawk", "Twinflame Tyrant"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    s.force_permanent_on_battlefield(0, "Twinflame Tyrant");
    let fog = s.force_permanent_on_battlefield(1, "Fog Bank");
    set_counters(&mut s, fog, CounterKind::PlusOnePlusOne, 1);
    clear_summoning_sickness(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().actions.len(), 2);
    for mode in 0..2 {
        let mut branch = s.clone();
        let (mut replay, _) = command(
            &mut branch,
            |action| matches!(action, Action::ChooseMode {mode: choice, ..} if *choice == mode),
        );
        for game in [&mut branch, &mut replay] {
            game.advance_to_active_step(0, StepKind::EndOfCombat);
            assert_eq!(game.life(0), 20);
            for creature in [hawk, fog] {
                assert_eq!(
                    game.game().state.permanents[creature]
                        .as_ref()
                        .unwrap()
                        .damage,
                    0
                );
            }
        }
    }
}

#[test]
fn foundations_discard_duress() {
    crate::assert_revealed_discard("Duress", &["Lightning Bolt", "Giant Growth"]);
}

#[test]
fn confiscate_competes_with_later_control_and_releases_its_permanent() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, permanent, permanent_named},
        play::{cast, settle, spend_colorless},
    };
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::permanent as columns, observation_rows::InputRows,
        },
        state::{
            effect::{EffectDuration, Modification},
            game_object::Target,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Confiscate", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.force_permanent_on_battlefield(1, "Island");
    cast(&mut s, "Confiscate");
    let (mut fork, _) = command(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ogre),
    );
    for s in [&mut s, &mut fork] {
        spend_colorless(s);
        settle(s);
        assert_eq!(permanent(s, ogre).controller, PlayerId(0));
        assert!(permanent(s, ogre).without_continuous_control);
        let view = Observation::for_player(s.game(), PlayerId(1));
        let row = view
            .opponent_permanents
            .iter()
            .position(|p| p.id == permanent(s, ogre).id.0 as i32)
            .unwrap();
        assert_eq!(
            view.opponent_permanents[row].entry_controller_id,
            Some(view.agent.id)
        );
        let encoded = InputRows::read(&view, &ObservationEncoderConfig::default()).unwrap();
        assert_eq!(
            encoded.row("opponent_permanents", row)[columns::CONTROL_DIFFERS_FROM_ENTRY],
            1.0
        );
        let affected = s.game().affected_permanent(ogre);
        s.game_mut().apply_continuous(
            None,
            PlayerId(1),
            affected,
            Modification::Control,
            EffectDuration::EndOfTurn,
        );
        assert_eq!(permanent(s, ogre).controller, PlayerId(1));
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(permanent(s, ogre).controller, PlayerId(0));
        let aura = card_of(s, permanent_named(s, "Confiscate"));
        move_card(s, aura, ZoneType::Graveyard);
        assert_eq!(permanent(s, ogre).controller, PlayerId(1));
        assert!(permanent(s, ogre).without_continuous_control);
    }
    assert_eq!(
        s.game().state.deterministic_hash(),
        fork.game().state.deterministic_hash()
    );
}

#[test]
fn confiscate_follows_its_own_controller_even_when_it_is_the_older_aura() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, permanent, permanent_named},
        play::{cast, settle},
    };
    use managym::state::{
        effect::{EffectDuration, Modification},
        game_object::Target,
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Confiscate"]);
    let land = s.force_permanent_on_battlefield(1, "Island");
    s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
    cast(&mut s, "Confiscate");
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);
    let aura = permanent_named(&s, "Confiscate");
    assert_eq!(permanent(&s, land).controller, PlayerId(0));
    let affected = s.game().affected_permanent(aura);
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        affected,
        Modification::Control,
        EffectDuration::Indefinite,
    );
    assert_eq!(permanent(&s, land).controller, PlayerId(1));
    let card = card_of(&s, aura);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(permanent(&s, land).controller, PlayerId(1));
    assert!(permanent(&s, land).tapped);
}

#[test]
fn confiscates_departure_removes_the_blocker_but_the_attacker_stays_blocked() {
    use crate::support::{
        game::{move_card, move_to_hand},
        inspect::{card_of, permanent, permanent_named},
        play::{cast, settle},
    };
    use managym::{
        agent::observation::Observation,
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Confiscate", "Gray Ogre", "Hill Giant", "Giant Growth"]);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let attacker = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Confiscate");
    assert!(s.choose_target(Target::Permanent(blocker)));
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Forest");
    move_to_hand(&mut s, "Giant Growth");
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.advance_to_active_step(1, StepKind::DeclareBlockers);
    s.declare_block();
    let aura = card_of(&s, permanent_named(&s, "Confiscate"));
    move_card(&mut s, aura, ZoneType::Graveyard);
    assert_eq!(permanent(&s, blocker).controller, PlayerId(1));
    let obs = Observation::for_player(s.game(), PlayerId(1));
    let row = |id| {
        obs.agent_permanents
            .iter()
            .find(|p| p.id == permanent(&s, id).id.0 as i32)
            .unwrap()
    };
    assert!(row(attacker).blocked);
    assert_eq!(row(blocker).blocking, None);
    s.advance_to_active_step(1, StepKind::EndOfCombat);
    assert_eq!(s.life(0), 20);
    assert_eq!(permanent(&s, attacker).damage, 0);
    assert_eq!(permanent(&s, blocker).damage, 0);
}

#[test]
fn blanchwood_armor_counts_the_auras_controllers_forests() {
    use crate::support::play::{cast, settle};
    use managym::state::{
        effect::{EffectDuration, Modification},
        game_object::Target,
    };
    let mut s = five_color_setup(&["Blanchwood Armor", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Blanchwood Armor");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    let affected = s.game().affected_permanent(ogre);
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        affected,
        Modification::Control,
        EffectDuration::Indefinite,
    );
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    s.force_permanent_on_battlefield(0, "Forest");
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
}

#[test]
fn cr_707_2_clone_copies_chimeric_staff_without_its_animation() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent_of,
        play::{activate, cast_clone_as, choose_mode, offers_ability, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Chimeric Staff", "Clone"]);
    let staff = s.force_permanent_on_battlefield(0, "Chimeric Staff");
    let animate = |s: &mut crate::support::game::Scenario, id, x| {
        activate(s, id, 0);
        choose_mode(s, x);
        spend_colorless(s);
        settle(s);
    };
    animate(&mut s, staff, 5);
    let original = s.game().characteristics(staff);
    assert_eq!(original.pt(), (5, 5));
    assert!(original.subtypes.iter().any(|name| name == "Construct"));
    let clone = cast_clone_as(&mut s, staff);
    let copy = permanent_of(&s, clone).unwrap();
    let view = s.game().characteristics(copy);
    assert!(view.types.is_artifact());
    assert!(!view.types.is_creature());
    assert!(view.subtypes.is_empty());
    assert!(offers_ability(&mut s, copy, 0));
    animate(&mut s, copy, 3);
    assert_eq!(s.game().characteristics(copy).pt(), (3, 3));
}

/// Telepathy shows its controller the opponent's hand while it is on the
/// battlefield, and the hand is hidden again once it leaves.
#[test]
fn telepathy_reveals_the_opponents_hand_only_while_on_the_battlefield() {
    use crate::support::{game::force_new_card_in_hand, inspect::card_of};
    use managym::{agent::observation::Observation, state::zone::ZoneType};
    let mut s = five_color_setup(&["Telepathy", "Plains"]);
    force_new_card_in_hand(&mut s, 1, "Plains");
    let seen = |s: &crate::support::game::Scenario| {
        Observation::for_player(s.game(), PlayerId(0))
            .opponent_cards
            .iter()
            .filter(|c| c.zone == ZoneType::Hand)
            .count()
    };
    assert_eq!(seen(&s), 0);
    let telepathy = s.force_permanent_on_battlefield(0, "Telepathy");
    assert_eq!(seen(&s), s.zone_size(1, ZoneType::Hand));
    let card = card_of(&s, telepathy);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(seen(&s), 0);
}

#[test]
fn confiscate_changes_controllers_without_moving_attachments() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, permanent, permanent_of},
        play::{activate, cast, cast_card, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Confiscate", "Gray Ogre", "Goldvein Pick", "Pacifism"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let equipment = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    activate(&mut s, equipment, 0);
    settle(&mut s);
    let pacifism = cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let aura = permanent_of(&s, pacifism).unwrap();
    let ogre_object = card_of(&s, ogre);
    s.advance_to_active_step(1, StepKind::Main);
    for target in [ogre, equipment, aura] {
        s.set_player_mana_pool(1, "4UU");
        let confiscate = force_new_card_in_hand(&mut s, 1, "Confiscate");
        cast_card(&mut s, confiscate);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(permanent(&s, target).controller, PlayerId(1));
        for attachment in [equipment, aura] {
            assert_eq!(
                permanent(&s, attachment).attached_object(),
                Some(ogre_object)
            );
        }
        if target == ogre {
            assert_eq!(permanent(&s, equipment).controller, PlayerId(0));
            assert_eq!(permanent(&s, aura).controller, PlayerId(0));
        }
    }
}

#[test]
fn fog_bank_requires_lethal_assignment_before_trample_can_hit_the_player() {
    use crate::support::{game::until_end_of_turn, inspect::permanent, play::choose_mode};
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };

    let mut s = five_color_setup(&["Fog Bank", "Wind Drake"]);
    let flyer = s.force_permanent_on_battlefield(0, "Wind Drake");
    let fog = s.force_permanent_on_battlefield(1, "Fog Bank");
    set_counters(&mut s, flyer, CounterKind::PlusOnePlusOne, 3);
    until_end_of_turn(
        &mut s,
        flyer,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    clear_summoning_sickness(&mut s, flyer);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, flyer);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_step(StepKind::CombatDamage);
    let amounts: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .map(|action| match action {
            Action::ChooseMode { mode, .. } => *mode,
            _ => panic!("expected a damage amount"),
        })
        .collect();
    assert_eq!(amounts, [2, 3, 4, 5]);
    choose_mode(&mut s, 2);
    assert_eq!(permanent(&s, fog).damage, 0);
    s.assert_life(1, 17);
}

#[test]
fn chimeric_staff_reanimation_resets_types_and_base_stats_but_keeps_pumps_and_damage() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters, until_end_of_turn, Scenario},
        inspect::permanent,
        play::{activate, choose_mode, pay_rest, settle},
    };
    use managym::state::{effect::Modification, permanent::CounterKind};

    let mut s = five_color_unfunded_setup(&["Chimeric Staff"]);
    let staff = s.force_permanent_on_battlefield(0, "Chimeric Staff");
    let animate = |s: &mut Scenario, x, mana| {
        s.set_player_mana_pool(0, mana);
        activate(s, staff, 0);
        choose_mode(s, x);
        pay_rest(s);
        settle(s);
    };
    animate(&mut s, 3, "3");
    until_end_of_turn(
        &mut s,
        staff,
        Modification::SetCreatureTypes(vec!["Snake".into()]),
    );
    until_end_of_turn(&mut s, staff, Modification::pump(-1, -1));
    set_counters(&mut s, staff, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[staff]
        .as_mut()
        .unwrap()
        .damage = 1;
    let animated = s.game().characteristics(staff);
    assert!(animated.has_subtype("Snake"));
    assert!(!animated.has_subtype("Construct"));
    assert_eq!(animated.pt(), (4, 4));
    animate(&mut s, 4, "4");
    let animated = s.game().characteristics(staff);
    assert!(animated.types.is_artifact() && animated.types.is_creature());
    assert!(animated.has_subtype("Construct"));
    assert!(!animated.has_subtype("Snake"));
    assert_eq!(animated.pt(), (5, 5));
    assert_eq!(permanent(&s, staff).damage, 1);
}

#[test]
fn annul_counters_artifacts_and_enchantments_but_not_other_spells() {
    crate::check_counterspell("Annul", "Sol Ring", "Gray Ogre");
    crate::check_counterspell("Annul", "Terrasymbiosis", "Gray Ogre");
}

#[test]
fn annul_copy_can_change_to_an_artifact_but_not_to_the_original() {
    use crate::support::{
        game::move_to_hand,
        inspect::{now, offered_targets_with_aliases, zone_of},
        play::{cast, cast_card, pay_rest, resolve_top, settle},
    };
    use managym::state::{
        card::{CardType, CardTypes},
        game_object::Target,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Annul", "Fork", "Sol Ring", "Illvoi Galeblade"]);
    let dual = move_to_hand(&mut s, "Sol Ring");
    s.game_mut().state[dual].types = CardTypes::new([CardType::Artifact, CardType::Enchantment]);

    cast_card(&mut s, dual);
    pay_rest(&mut s);
    let dual_target = Target::StackSpell(now(&s, dual));
    let flash = move_to_hand(&mut s, "Illvoi Galeblade");
    s.game_mut().state[flash].types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    cast_card(&mut s, flash);
    pay_rest(&mut s);
    let flash_target = Target::StackSpell(now(&s, flash));
    let original = cast(&mut s, "Annul");
    let targets = offered_targets_with_aliases(&s);
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&dual_target) && targets.contains(&flash_target));
    assert!(s.choose_target(dual_target));
    pay_rest(&mut s);

    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(now(&s, original))));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_targets_with_aliases(&s), vec![flash_target]);
    assert!(s.choose_target(flash_target));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, flash), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, dual), Some(ZoneType::Stack));
    assert_eq!(zone_of(&s, original), Some(ZoneType::Stack));
    settle(&mut s);
    assert_eq!(zone_of(&s, original), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, dual), Some(ZoneType::Graveyard));
}

/// Bedlam: no creature may block, so the walk through the block declaration
/// offers nothing.
#[test]
fn bedlam_stops_every_creature_from_blocking() {
    use crate::support::game::clear_summoning_sickness;
    let mut s = five_color_setup(&["Bedlam", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Bedlam");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    let blocks = crate::walk_block_declaration(&mut s);
    assert!(blocks.is_empty(), "{blocks:?}");
}

/// Show and Tell: each player may put a permanent card from hand onto the battlefield.
#[test]
fn show_and_tell_lets_each_player_put_a_card_onto_the_battlefield() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::play::{cast, select_card, settle, spend_colorless};
    let mut s = five_color_setup(&["Show and Tell", "Gray Ogre"]);
    let mine = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let theirs = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Show and Tell");
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    select_card(&mut s, mine);
    select_card(&mut s, theirs);
    settle(&mut s);
    use managym::state::zone::ZoneType;
    assert_eq!(
        crate::support::inspect::zone_of(&s, mine),
        Some(ZoneType::Battlefield)
    );
    assert_eq!(
        crate::support::inspect::zone_of(&s, theirs),
        Some(ZoneType::Battlefield)
    );
}

/// Show and Tell rulings: nothing is chosen on cast; the active player picks first,
/// then the opponent, and both cards enter together only after both choices.
#[test]
fn show_and_tell_chooses_on_resolution_in_turn_order_and_enters_simultaneously() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, resolve_top, select_card, settle, spend_colorless};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Show and Tell", "Gray Ogre"]);
    let mine = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let theirs = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Show and Tell");
    spend_colorless(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    select_card(&mut s, mine);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Hand));
    select_card(&mut s, theirs);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Battlefield));
}

/// CR 303.4f: an Aura put onto the battlefield without being cast needs a legal
/// object already on the battlefield; a creature entering with it does not count.
#[test]
fn show_and_tell_leaves_an_aura_in_hand_when_nothing_on_the_battlefield_can_be_enchanted() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, resolve_top, select_card, settle, spend_colorless};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Show and Tell", "Pacifism", "Gray Ogre"]);
    let aura = force_new_card_in_hand(&mut s, 0, "Pacifism");
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast(&mut s, "Show and Tell");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, aura);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
}

fn pool_total(s: &crate::support::game::Scenario, player: usize) -> u16 {
    s.game().state.players[player].mana_pool.mana().total()
}

/// Turn 3 of a game where player 0 has Carpet of Flowers and the opponent
/// controls `islands` Islands, stopped at the beginning of player 0's first
/// main phase.
fn carpet_first_main(islands: usize) -> crate::support::game::Scenario {
    use crate::support::game::five_color_unfunded_setup;
    let mut s = five_color_unfunded_setup(&["Carpet of Flowers"]);
    s.force_permanent_on_battlefield(0, "Carpet of Flowers");
    for _ in 0..islands {
        s.force_permanent_on_battlefield(1, "Island");
    }
    s.advance_to_active_step(1, StepKind::Draw);
    s.advance_to_active_step(0, StepKind::Main);
    s
}

fn resolve_carpet_trigger(s: &mut crate::support::game::Scenario, accept: bool) {
    use crate::support::play::{choose, target_opponent};
    target_opponent(s);
    s.pass_priority();
    s.pass_priority();
    if accept {
        choose(s, |a| matches!(a, Action::PayCost { .. }));
        choose(s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    } else {
        choose(s, |a| matches!(a, Action::Decline { .. }));
    }
}

#[test]
fn carpet_of_flowers_adds_x_mana_once_and_skips_the_second_main_phase() {
    let mut s = carpet_first_main(2);
    resolve_carpet_trigger(&mut s, true);
    assert_eq!(pool_total(&s, 0), 2);
    // Mana was added with this ability this turn: it does not trigger again.
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn carpet_of_flowers_declined_first_main_triggers_again_in_the_second() {
    let mut s = carpet_first_main(3);
    resolve_carpet_trigger(&mut s, false);
    assert_eq!(pool_total(&s, 0), 0);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    resolve_carpet_trigger(&mut s, true);
    assert_eq!(pool_total(&s, 0), 3);
}

#[test]
fn carpet_of_flowers_adding_no_mana_does_not_use_it_up() {
    use crate::support::play::target_opponent;
    // No Islands: it still triggers and targets (the only gate is "haven't
    // added mana with this ability"), but X = 0 offers nothing and spends
    // nothing, so it triggers again in the second main phase.
    let mut s = carpet_first_main(0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(pool_total(&s, 0), 0);
    s.force_permanent_on_battlefield(1, "Island");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    target_opponent(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
}

#[test]
fn carpet_of_flowers_island_arriving_in_response_counts_at_resolution() {
    use crate::support::play::{choose, target_opponent};
    let mut s = carpet_first_main(0);
    target_opponent(&mut s);
    s.force_permanent_on_battlefield(1, "Island");
    s.pass_priority();
    s.pass_priority();
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert_eq!(pool_total(&s, 0), 1);
}

#[test]
fn carpet_of_flowers_island_removed_in_response_adds_nothing_and_stays_unused() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        inspect::card_of,
        play::target_opponent,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Carpet of Flowers"]);
    s.force_permanent_on_battlefield(0, "Carpet of Flowers");
    let island = s.force_permanent_on_battlefield(1, "Island");
    s.advance_to_active_step(1, StepKind::Draw);
    s.advance_to_active_step(0, StepKind::Main);
    target_opponent(&mut s);
    // In response, the opponent's only Island leaves: the intervening "if"
    // fails on resolution (CR 603.4) and the ability does nothing.
    let card = card_of(&s, island);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(pool_total(&s, 0), 0);
    assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    // Nothing was added, so the use is unspent and it triggers in main 2.
    s.force_permanent_on_battlefield(1, "Island");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    target_opponent(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
}
