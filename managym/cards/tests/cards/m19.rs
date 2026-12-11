//! Tests for cards filed in `src/m19.rs`, in card order.

use crate::support::{game::five_color_setup, inspect::pt_modifications};
use managym::flow::turn::StepKind;

/// Leonin Vanguard's combat trigger checks for three creatures as it
/// triggers and resolves: with two it does nothing; with three it gets
/// +1/+1 until end of turn and its controller gains 1 life.
#[test]
fn leonin_vanguard_grows_and_gains_life_with_three_creatures() {
    for (others, bonus, life) in [(1, (0, 0), 20), (2, (1, 1), 21)] {
        let mut s = five_color_setup(&["Leonin Vanguard", "Gray Ogre"]);
        let vanguard = s.force_permanent_on_battlefield(0, "Leonin Vanguard");
        for _ in 0..others {
            s.force_permanent_on_battlefield(0, "Gray Ogre");
        }
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        assert_eq!(pt_modifications(&s, vanguard), bonus, "{others} others");
        s.assert_life(0, life);
    }
}

/// Volley Veteran deals damage equal to its controller's Goblins, itself
/// included, to target creature an opponent controls.
#[test]
fn leonin_vanguard_rechecks_the_threshold_but_keeps_a_resolved_bonus() {
    use crate::support::{
        game::{move_card, until_end_of_turn},
        inspect::card_of,
        play::settle,
    };
    use managym::state::{effect::Modification, zone::ZoneType};

    for (initial, final_count, expected) in [(2, 3, 0), (3, 2, 0), (3, 3, 1)] {
        let mut s = five_color_setup(&["Leonin Vanguard", "Gray Ogre"]);
        let vanguard = s.force_permanent_on_battlefield(0, "Leonin Vanguard");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let third = if initial == 3 {
            s.force_permanent_on_battlefield(0, "Gray Ogre")
        } else {
            s.force_permanent_on_battlefield(0, "Island")
        };
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        assert_eq!(
            s.game().state.stack_objects.len(),
            usize::from(initial == 3)
        );
        if initial == 2 {
            until_end_of_turn(&mut s, third, Modification::BecomeCreature);
            until_end_of_turn(&mut s, third, Modification::pump(2, 2));
            assert!(s.game().characteristics(third).is_creature());
        }
        if final_count == 2 {
            let card = card_of(&s, third);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        s.assert_life(0, 20 + expected);
        let card = card_of(&s, ogre);
        move_card(&mut s, card, ZoneType::Graveyard);
        assert_eq!(pt_modifications(&s, vanguard), (expected, expected));
    }
}

#[test]
fn volley_veteran_deals_damage_equal_to_your_goblins() {
    use crate::support::inspect::permanent;
    let mut s = five_color_setup(&["Volley Veteran", "Fanatical Firebrand", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    use crate::support::{
        game::move_card,
        inspect::card_of,
        play::{enter_until_target, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    enter_until_target(&mut s, "Volley Veteran");
    assert!(s.choose_target(Target::Permanent(giant)));
    let mut changed = s.clone();
    let firebrand = changed.battlefield_permanents_named(0, "Fanatical Firebrand")[0];
    let card = card_of(&changed, firebrand);
    move_card(&mut changed, card, ZoneType::Graveyard);
    settle(&mut changed);
    assert_eq!(permanent(&changed, giant).damage, 1);
    settle(&mut s);
    assert_eq!(permanent(&s, giant).damage, 2);
}

#[test]
fn token_producer_heroic_reinforcements() {
    use crate::support::{game::five_color_setup, play::play_and_settle};
    let mut s = five_color_setup(&["Heroic Reinforcements", "Gray Ogre"]);
    let earlier = s.force_permanent_on_battlefield(0, "Gray Ogre");
    play_and_settle(&mut s, "Heroic Reinforcements");
    assert_eq!(s.game().characteristics(earlier).pt(), (3, 3));
    assert!(s
        .game()
        .characteristics(earlier)
        .keywords
        .has(managym::state::card::Keyword::Haste));
    crate::assert_creature_tokens(
        &s,
        "Soldier",
        2,
        (2, 2),
        &[managym::state::mana::Color::White],
        &[managym::state::card::Keyword::Haste],
    );
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(s.game().characteristics(late).pt(), (2, 2));
    assert!(!s
        .game()
        .characteristics(late)
        .keywords
        .has(managym::state::card::Keyword::Haste));
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    for id in s.battlefield_permanents_named(0, "Soldier Token") {
        let face = s.game().characteristics(id);
        assert_eq!(face.pt(), (1, 1));
        assert!(!face.keywords.has(managym::state::card::Keyword::Haste));
    }
}

#[test]
fn token_producer_lathliss_dragon_queen() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Lathliss, Dragon Queen", "Shivan Dragon"]);
    enter_and_settle(&mut s, "Lathliss, Dragon Queen");
    enter_and_settle(&mut s, "Shivan Dragon");
    crate::assert_creature_tokens(
        &s,
        "Dragon",
        1,
        (5, 5),
        &[managym::state::mana::Color::Red],
        &[managym::state::card::Keyword::Flying],
    );
    let queen = crate::support::inspect::permanent_named(&s, "Lathliss, Dragon Queen");
    crate::support::play::activate(&mut s, queen, 0);
    crate::support::play::settle(&mut s);
    assert_eq!(s.game().characteristics(queen).pt(), (7, 6));
    for name in ["Shivan Dragon", "Dragon Token"] {
        let dragon = crate::support::inspect::permanent_named(&s, name);
        assert_eq!(s.game().characteristics(dragon).pt(), (6, 5));
    }
}

#[test]
fn lathliss_makes_one_token_for_each_other_dragon_in_her_entry_batch() {
    let mut s = five_color_setup(&[
        "Genesis Wave",
        "Lathliss, Dragon Queen",
        "Shivan Dragon",
        "Rapacious Dragon",
    ]);
    crate::resolve_genesis_wave_into(
        &mut s,
        &[
            "Lathliss, Dragon Queen",
            "Shivan Dragon",
            "Rapacious Dragon",
        ],
        6,
    );
    assert_eq!(s.battlefield_permanents_named(0, "Dragon Token").len(), 2);
}

#[test]
fn printed_creature_gigantosaurus() {
    crate::printed_creature_combat("Gigantosaurus", 10, 10, &[]);
}

#[test]
fn foundations_permanent_meteor_golem() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, zone_of};
    use crate::support::play::{cast, pass_until, settle, spend_colorless};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Meteor Golem", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(1, "Island");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Meteor Golem");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!s.choose_target(Target::Permanent(land)));
    assert!(!s.choose_target(Target::Permanent(own)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn foundations_grant_aggressive_mammoth() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::{card_of, keywords};
    use managym::state::card::Keyword;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Aggressive Mammoth", "Gray Ogre", "Hill Giant"]);
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Hill Giant");
    let base = s.game().characteristics(ally).pt();
    let source = s.force_permanent_on_battlefield(0, "Aggressive Mammoth");
    assert!(keywords(&s, ally).has(Keyword::Trample));
    assert!(!keywords(&s, enemy).has(Keyword::Trample));
    assert!(keywords(&s, other).has(Keyword::Trample));
    assert_eq!(s.game().characteristics(enemy).pt(), base);
    let card = card_of(&s, source);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(ally).pt(), base);
    assert!(!keywords(&s, ally).has(Keyword::Trample));
}

#[test]
fn foundations_5f_exclusion_mage() {
    crate::bounces_an_opposing_creature("Exclusion Mage");
}

#[test]
fn foundations_5f_herald_of_faith() {
    let (s, ..) = crate::attack_and_resolve("Herald of Faith");
    assert_eq!((s.life(0), s.life(1)), (22, 20));
}

/// "It deals 1 damage to any target": both players and every creature are
/// offered, its own controller's included.
#[test]
fn foundations_5f_skeleton_archer() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::offered_targets;
    use crate::support::play::{enter_until_target, settle};
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["Skeleton Archer", "Gray Ogre"]);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Skeleton Archer");
    let offers = offered_targets(&s);
    for target in [
        Target::Player(PlayerId(0)),
        Target::Player(PlayerId(1)),
        Target::Permanent(ours),
        Target::Permanent(theirs),
    ] {
        assert!(offers.contains(&target), "{target:?}");
    }
    let mut player = s.clone();
    assert!(player.choose_target(Target::Player(PlayerId(1))));
    settle(&mut player);
    player.assert_life(1, 19);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[theirs].as_ref().unwrap().damage,
        1
    );
    s.assert_life(1, 20);
}

/// "It deals 2 damage to target player or planeswalker": the shared
/// player-or-planeswalker target never offers a creature.
#[test]
fn foundations_5f_viashino_pyromancer() {
    use crate::support::game::five_color_setup;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Viashino Pyromancer", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let walker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::make_planeswalker(&mut s, walker);
    crate::support::game::set_counters(&mut s, walker, CounterKind::Loyalty, 3);
    let offers = [
        Target::Player(PlayerId(0)),
        Target::Player(PlayerId(1)),
        Target::Permanent(walker),
    ];
    let mut at_walker = s.clone();
    crate::enter_choosing(
        &mut at_walker,
        "Viashino Pyromancer",
        &offers,
        Target::Permanent(walker),
    );
    assert_eq!(
        crate::support::inspect::counters_of(&at_walker, walker, CounterKind::Loyalty),
        1
    );
    at_walker.assert_life(1, 20);
    crate::enter_choosing(
        &mut s,
        "Viashino Pyromancer",
        &offers,
        Target::Player(PlayerId(1)),
    );
    s.assert_life(1, 18);
}

/// "{3}{U}{U}: Draw two cards."
#[test]
fn foundations_5f_mystic_archaeologist() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{activate, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Mystic Archaeologist"]);
    let archaeologist = s.force_permanent_on_battlefield(0, "Mystic Archaeologist");
    s.set_player_mana_pool(0, "3UU");
    activate(&mut s, archaeologist, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// "{2}, {T}: Each opponent loses 1 life and you gain 1 life": a tap cost,
/// so a summoning-sick Neonate is not offered the ability.
#[test]
fn foundations_5f_vampire_neonate() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::can_activate,
        play::{activate, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Vampire Neonate"]);
    let neonate = s.force_permanent_on_battlefield(0, "Vampire Neonate");
    s.set_player_mana_pool(0, "2");
    assert!(!can_activate(&s, neonate));
    clear_summoning_sickness(&mut s, neonate);
    activate(&mut s, neonate, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (21, 19));
}

/// "As long as you control a Dragon, this creature has flying": an
/// opponent's Dragon grants nothing; flying ends when the Dragon leaves.
#[test]
fn foundations_5f_kargan_dragonrider() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, keywords},
    };
    use managym::state::{card::Keyword, zone::ZoneType};
    let mut s = five_color_setup(&["Kargan Dragonrider", "Lathliss, Dragon Queen"]);
    let rider = s.force_permanent_on_battlefield(0, "Kargan Dragonrider");
    assert!(!keywords(&s, rider).has(Keyword::Flying));
    s.force_permanent_on_battlefield(1, "Lathliss, Dragon Queen");
    assert!(!keywords(&s, rider).has(Keyword::Flying));
    let dragon = s.force_permanent_on_battlefield(0, "Lathliss, Dragon Queen");
    assert!(keywords(&s, rider).has(Keyword::Flying));
    let card = card_of(&s, dragon);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert!(!keywords(&s, rider).has(Keyword::Flying));
}

#[test]
fn kargan_dragonrider_gaining_flying_does_not_undo_a_block() {
    use crate::support::{
        game::{clear_summoning_sickness, enters_battlefield_with_triggers},
        inspect::{keywords, permanent},
        play::attack_with,
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Kargan Dragonrider", "Shivan Dragon", "Hill Giant"]);
    let rider = s.force_permanent_on_battlefield(0, "Kargan Dragonrider");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, rider);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rider);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    assert!(s.game().state.combat.as_ref().unwrap().is_blocked(rider));
    enters_battlefield_with_triggers(&mut s, 0, "Shivan Dragon");
    assert!(keywords(&s, rider).has(Keyword::Flying));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(permanent(&s, giant).damage, 2);
    s.assert_life(1, 20);
}

#[test]
fn entry_choice_diamond_mare() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_entry_value, resolve_top, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Diamond Mare", "Gray Ogre", "Llanowar Elves"]);
    cast(&mut s, "Diamond Mare");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Green");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    s.assert_life(0, 20);
    cast(&mut s, "Llanowar Elves");
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn entry_choice_each_controller_answers_in_apnap_order() {
    use crate::support::{
        game::{move_from_library, plant_in_graveyard},
        play::{cast_card, choose_entry_value, resolve_top},
    };
    use managym::{
        flow::turn::StepKind,
        state::{ability::Effect, game_object::PlayerId, mana::Color, zone::ZoneType},
    };
    let mut s =
        crate::support::game::five_color_setup(&["Diamond Mare", "Rise of the Dark Realms"]);
    s.advance_to_active_step(1, StepKind::Main);
    for owner in 0..2 {
        plant_in_graveyard(&mut s, owner, "Diamond Mare");
    }
    // A simultaneous return under the owners' control, with seat one active.
    let spell = move_from_library(&mut s, 1, "Rise of the Dark Realms", ZoneType::Hand);
    let Effect::Move { under, .. } = &mut s.game_mut().state[spell]
        .spell_effects
        .effects_mut()
        .unwrap()[0]
    else {
        unreachable!()
    };
    *under = Some(managym::state::ability::EntersUnder::Owner);
    s.set_player_mana_pool(1, "7BB");
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    for (owner, color) in [(1, "Blue"), (0, "Green")] {
        assert_eq!(s.action_space().player, Some(PlayerId(owner)));
        assert!(s.battlefield_permanents_named(1, "Diamond Mare").is_empty());
        choose_entry_value(&mut s, color);
    }
    for (owner, color) in [(1, Color::Blue), (0, Color::Green)] {
        let id = s.battlefield_permanents_named(owner, "Diamond Mare")[0];
        assert_eq!(
            s.game().state.permanents[id]
                .as_ref()
                .unwrap()
                .chosen
                .as_deref(),
            Some(&managym::state::permanent::ValueChoice::Color(color))
        );
    }
}

#[test]
fn cr_201_2b_contract_excludes_a_nameless_demon() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::permanent_of,
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            effect::{EffectDuration, Modification},
            game_object::PlayerId,
            zone::ZoneType,
        },
    };

    let demons = ["Desecration Demon", "Abyssal Harvester", "Arbiter of Woe"];
    let mut s = five_color_setup(&[
        "Liliana's Contract",
        "Gray Ogre",
        "Rune-Scarred Demon",
        demons[0],
        demons[1],
        demons[2],
    ]);
    for demon in demons {
        s.force_permanent_on_battlefield(0, demon);
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Liliana's Contract");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 4);
    s.assert_life(0, 16);
    let hidden = pin_top(&mut s, &["Gray Ogre"])[0];
    let manifest = s.game_mut().manifest(hidden, PlayerId(0));
    let manifest = permanent_of(&s, manifest).unwrap();
    let affected = s.game().affected_permanent(manifest).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::AddSubtypes(vec!["Demon".into()]),
        EffectDuration::Indefinite,
    );
    s.advance_to_active_step(0, StepKind::Upkeep);
    let view = s.game().characteristics(manifest);
    assert!(view.name.is_empty());
    assert!(view.subtypes.iter().any(|name| name == "Demon"));
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());

    s.force_permanent_on_battlefield(0, "Rune-Scarred Demon");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let mut lost_demon = s.clone();
    let demon = lost_demon.battlefield_permanents_named(0, "Rune-Scarred Demon")[0];
    let card = crate::support::inspect::card_of(&lost_demon, demon);
    lost_demon.game_mut().move_object(card, ZoneType::Hand);
    resolve_top(&mut lost_demon);
    assert!(!lost_demon.game().is_game_over());
    resolve_top(&mut s);
    s.assert_winner(0);
}

#[test]
fn vivien_selects_a_creature_from_four_and_can_destroy_a_flyer() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, pin_top},
        inspect::{card_of, zone_of},
        play::{activate, choose, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Vivien Reid", "Gray Ogre", "Lightning Bolt", "Wind Drake"]);
    let vivien = enter_battlefield(&mut s, "Vivien Reid");
    let top = pin_top(
        &mut s,
        &["Lightning Bolt", "Gray Ogre", "Forest", "Mountain"],
    );
    activate(&mut s, vivien, 0);
    resolve_top(&mut s);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard {object, ..} if *object == top[0])));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard {object, ..} if *object == top[1]),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let flyer = enter_battlefield(&mut s, "Wind Drake");
    let object = card_of(&s, flyer);
    activate(&mut s, vivien, 1);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(flyer)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

#[test]
fn integrated_vivien_emblem_survives_combat_death_and_opponent_sees_it() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::counters_of,
        play::{activate, choose, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        flow::{combat::AttackTarget, turn::StepKind},
        state::{card::Keyword, game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Vivien Reid", "Hill Giant"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    for seat in 0..2 {
        s.set_player_mana_pool(
            seat,
            "CCCCCCCCCCCCCCCCWWWWWWWWUUUUUUUUBBBBBBBBRRRRRRRRGGGGGGGG",
        );
    }
    let vivien = crate::support::game::put_onto_battlefield(&mut s, 0, "Vivien Reid");
    set_counters(&mut s, vivien, CounterKind::Loyalty, 10);
    let own_giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, opp_giant);

    // -8 creates Vivien's emblem; Vivien left at 2 loyalty.
    activate(&mut s, vivien, 2);
    settle(&mut s);
    assert_eq!(counters_of(&s, vivien, CounterKind::Loyalty), 2);

    // Opponent attacks Vivien with 3/3 Hill Giant -> Vivien dies!
    let vivien_obj = s.game().permanent_object(vivien).unwrap();
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(
            &mut s,
            |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == opp_giant && *obj == vivien_obj),
        );
    }
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().state.permanents[vivien].is_none());
    assert_eq!(s.game().characteristics(own_giant).pt(), (5, 5));
    assert!(s
        .game()
        .characteristics(own_giant)
        .keywords
        .has(Keyword::Indestructible));

    // Opponent viewer sees the emblem in command zone.
    let opp_obs = Observation::for_player(s.game(), PlayerId(1));
    let opp_emblems: Vec<_> = opp_obs
        .opponent_cards
        .iter()
        .filter(|row| row.zone == ZoneType::Command)
        .collect();
    assert_eq!(
        opp_emblems.len(),
        1,
        "opponent viewer sees Vivien's emblem after Vivien dies"
    );
}

/// 2018-07-13 ruling: the replacement applies while resolving, when countered
/// and when discarded.
#[test]
fn nexus_of_fate_never_reaches_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{now, zone_of},
        play::{cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Nexus of Fate", "Counterspell"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    let nexus = force_new_card_in_hand(&mut s, 0, "Nexus of Fate");
    let discarded = force_new_card_in_hand(&mut s, 0, "Nexus of Fate");
    s.game_mut().move_object(discarded, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, now(&s, discarded)), Some(ZoneType::Library));

    s.game_mut().scenario_refresh_priority().unwrap();
    let mut countered = s.clone();
    cast_card(&mut countered, nexus);
    countered.set_player_mana_pool(0, "UU");
    let counter = force_new_card_in_hand(&mut countered, 0, "Counterspell");
    cast_card(&mut countered, counter);
    assert!(countered.choose_target(Target::StackSpell(now(&countered, nexus))));
    settle(&mut countered);
    assert_eq!(
        zone_of(&countered, now(&countered, nexus)),
        Some(ZoneType::Library)
    );

    cast_card(&mut s, nexus);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, nexus)), Some(ZoneType::Library));
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| s.game().state.turn.turn_number > turn && s.current_step() == StepKind::Main,
        "no next turn".into(),
    );
    assert_eq!(s.active_player(), 0, "the extra turn is the caster's");
}
