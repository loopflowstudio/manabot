//! Tests for cards filed in `src/khm.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::{keywords, offered_targets},
    play::{activate, offers_ability, settle},
};
use managym::{
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{PlayerId, Target},
    },
};

fn coils(s: &crate::support::game::Scenario) -> usize {
    s.game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|permanent| s.game().state[permanent.object].name == "Koma's Coil")
        .count()
}

/// Koma makes a Coil at each player's upkeep. Sacrificing one taps a target
/// (Koma itself included) whose other abilities then stay unusable until the
/// turn ends; the other
/// mode makes Koma indestructible.
#[test]
fn koma_coils_each_upkeep_and_sacrifices_them_to_lock_or_protect() {
    let mut s = five_color_setup(&["Koma, Cosmos Serpent"]);
    let koma = s.force_permanent_on_battlefield(0, "Koma, Cosmos Serpent");
    let clue = s
        .game_mut()
        .create_token("token.clue", PlayerId(0))
        .unwrap();
    s.game_mut().create_token("token.komas_coil", PlayerId(0));
    assert!(offers_ability(&mut s, clue, 0));

    activate(&mut s, koma, 0);
    assert!(
        offered_targets(&s).contains(&Target::Permanent(koma)),
        "\"tap target permanent\" may name Koma itself"
    );
    assert!(s.choose_target(Target::Permanent(clue)));
    settle(&mut s);
    assert_eq!(coils(&s), 0);
    assert!(s.game().state.permanents[clue].as_ref().unwrap().tapped);
    assert!(s.game().activations_prohibited(clue));
    assert!(!offers_ability(&mut s, clue, 0));
    assert!(
        !offers_ability(&mut s, koma, 0),
        "no other Serpent to sacrifice"
    );

    s.game_mut().create_token("token.komas_coil", PlayerId(0));
    activate(&mut s, koma, 1);
    settle(&mut s);
    assert!(keywords(&s, koma).has(Keyword::Indestructible));

    s.advance_to_active_step(1, StepKind::Draw);
    assert_eq!(coils(&s), 1, "the opponent's upkeep makes a Coil");
    assert!(!s.game().activations_prohibited(clue));
    assert!(!keywords(&s, koma).has(Keyword::Indestructible));
}

/// Seize the Spoils discards a chosen card as it is cast, then draws two and
/// makes a Treasure.
#[test]
fn seize_the_spoils_discards_a_chosen_card_then_draws_two_and_makes_a_treasure() {
    use managym::state::zone::ZoneType;
    for auto in [false, true] {
        let s = crate::support::play::cast_discarding_a_chosen_card("Seize the Spoils", 3, auto);
        // The Ogre and two drawn cards.
        assert_eq!(s.zone_size(0, ZoneType::Hand), 3);
        assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    }
}

#[test]
fn fynn_poison_and_herald_loss_protection() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        state::{permanent::CounterKind, zone::ZoneType},
    };
    for protected in [false, true] {
        let mut s = five_color_setup(&["Fynn, the Fangbearer", "Herald of Eternal Dawn"]);
        let fynn = s.force_permanent_on_battlefield(0, "Fynn, the Fangbearer");
        clear_summoning_sickness(&mut s, fynn);
        s.game_mut().state.players[1]
            .counters
            .change(CounterKind::Poison, 8);
        let herald =
            protected.then(|| s.force_permanent_on_battlefield(1, "Herald of Eternal Dawn"));
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, fynn);
        while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            s.decline_block();
        }
        s.advance_to_step(StepKind::EndOfCombat);
        for viewer in [0, 1] {
            let obs = Observation::for_player(s.game(), PlayerId(viewer));
            let poisoned = if viewer == 1 {
                &obs.agent
            } else {
                &obs.opponent
            };
            assert_eq!(poisoned.counters["poison"], 10);
        }
        assert_eq!(s.game().is_game_over(), !protected);
        if let Some(herald) = herald {
            s.game_mut().state.players[1].drew_when_empty = true;
            s.pass_priority();
            assert!(!s.game().state.players[1].drew_when_empty);
            for permanent in [fynn, herald] {
                let object = s.game().permanent_object(permanent).unwrap();
                s.game_mut().move_object(object, ZoneType::Exile);
            }
            s.pass_priority();
        }
        s.assert_winner(0);
        assert_eq!(s.game().state.loss(1).unwrap().reason(), Some("poison"));
    }
}

#[test]
fn axe_equipped_fynn_poisons_in_both_damage_steps() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, state::permanent::CounterKind};

    let mut s = five_color_setup(&["Leyline Axe", "Fynn, the Fangbearer"]);
    let axe = s.force_permanent_on_battlefield(0, "Leyline Axe");
    let fynn = s.force_permanent_on_battlefield(0, "Fynn, the Fangbearer");
    clear_summoning_sickness(&mut s, fynn);
    s.set_player_mana_pool(0, "3");
    activate(&mut s, axe, 0);
    assert!(s.choose_target(Target::Permanent(fynn)));
    settle(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, fynn);
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(
        s.game().state.players[1].counters.get(CounterKind::Poison),
        4
    );
    s.assert_life(1, 16);
}

#[test]
fn immersturm_predator_grows_when_it_becomes_tapped_unless_its_one_target_is_gone() {
    use crate::support::{
        game::{move_card, plant_in_graveyard},
        inspect::{card_of, counters_of, offered_targets, tapped, zone_of},
        play::{choose, select_card},
    };
    use managym::state::zone::ZoneType;
    use managym::{agent::action::Action, state::permanent::CounterKind::PlusOnePlusOne};

    let mut s = five_color_setup(&["Immersturm Predator", "Gray Ogre", "Craw Wurm"]);
    let predator = s.force_permanent_on_battlefield(0, "Immersturm Predator");
    let fodder = [0, 1].map(|_| {
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        card_of(&s, ogre)
    });
    let wurm = plant_in_graveyard(&mut s, 1, "Craw Wurm");
    activate(&mut s, predator, 0);
    select_card(&mut s, fodder[0]);
    s.advance_until(
        |s| !offered_targets(s).is_empty(),
        "the tap trigger chooses up to one graveyard card".into(),
    );
    assert!(tapped(&s, predator));
    assert!(keywords(&s, predator).has(Keyword::Indestructible));
    let wurm_target = Target::GraveyardCard(wurm);
    assert!(offered_targets(&s).contains(&wurm_target));
    let pending = s.game().clone();

    assert!(s.choose_target(wurm_target));
    settle(&mut s);
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Exile));
    assert_eq!(counters_of(&s, predator, PlusOnePlusOne), 1);

    // CR 608.2b: with its one target gone, the ability doesn't resolve.
    *s.game_mut() = pending.clone();
    assert!(s.choose_target(wurm_target));
    move_card(&mut s, wurm, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(counters_of(&s, predator, PlusOnePlusOne), 0);

    // Choosing no target, it still grows.
    *s.game_mut() = pending;
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, predator, PlusOnePlusOne), 1);
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Graveyard));

    // Already tapped, "tap it" doesn't make it become tapped again.
    activate(&mut s, predator, 0);
    select_card(&mut s, fodder[1]);
    settle(&mut s);
    assert_eq!(counters_of(&s, predator, PlusOnePlusOne), 1);
}

#[test]
fn immersturm_predator_does_not_tap_itself_to_use_its_trigger() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{counters, tapped},
        play::{attack_with, offers_ability},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Immersturm Predator"]);
    let predator = s.force_permanent_on_battlefield(0, "Immersturm Predator");
    assert!(
        !offers_ability(&mut s, predator, 0),
        "no other creature to sacrifice"
    );
    s.pass_priority();
    settle(&mut s);
    assert!(!tapped(&s, predator));
    assert_eq!(counters(&s, predator), 0);

    clear_summoning_sickness(&mut s, predator);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, predator);
    assert!(tapped(&s, predator));
    settle(&mut s);
    assert_eq!(counters(&s, predator), 1);
}

#[test]
fn foundations_spell_snakeskin_veil() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Snakeskin Veil", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Snakeskin Veil");
    assert!(s.choose_target(Target::Permanent(subject)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), (4, 4));
    assert!(s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(subject).pt(), (4, 4));
    assert!(!s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Hexproof));
}

#[test]
fn foundations_permanent_youthful_valkyrie() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{counters, permanent_named};
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Youthful Valkyrie", "Gray Ogre", "Serra Angel"]);
    enter_and_settle(&mut s, "Youthful Valkyrie");
    let source = permanent_named(&s, "Youthful Valkyrie");
    assert_eq!(counters(&s, source), 0);
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters(&s, permanent_named(&s, "Gray Ogre")), 0);
    assert_eq!(counters(&s, source), 0);
    enter_and_settle(&mut s, "Serra Angel");
    assert_eq!(counters(&s, source), 1);
}

#[test]
fn foundations_5d_goldvein_pick() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{activate, attack_with, settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Goldvein Pick", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    for id in [ogre, giant] {
        crate::support::game::clear_summoning_sickness(&mut s, id);
    }
    let gear = s.force_permanent_on_battlefield(0, "Goldvein Pick");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, gear, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    let mut other = s.clone();
    for (branch, attacker, count) in [(&mut s, ogre, 1), (&mut other, giant, 0)] {
        branch.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(branch, attacker);
        branch.advance_to_active_step(0, StepKind::PostcombatMain);
        assert_eq!(
            branch
                .battlefield_permanents_named(0, "Treasure Token")
                .len(),
            count
        );
    }
}

/// "{T}: Target creature gains haste until end of turn": a summoning-sick
/// Gray Ogre is asked to attack this turn and loses haste at cleanup.
#[test]
fn foundations_5f_axgard_cavalry() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::keywords,
        play::{activate, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };
    let mut s = five_color_setup(&["Axgard Cavalry", "Gray Ogre"]);
    let cavalry = s.force_permanent_on_battlefield(0, "Axgard Cavalry");
    clear_summoning_sickness(&mut s, cavalry);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mut unhasted = s.clone();
    activate(&mut s, cavalry, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let asked = crate::walk_attack_declaration(&mut s, &[ogre]);
    assert!(asked.contains(&(ogre, vec![true, false])), "{asked:?}");
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ogre).has(Keyword::Haste));

    unhasted.advance_to_active_step(0, StepKind::DeclareAttackers);
    let asked = crate::walk_attack_declaration(&mut unhasted, &[]);
    assert!(
        asked.iter().all(|(creature, _)| *creature != ogre),
        "{asked:?}"
    );
}

#[test]
fn cr_111_4_dwarven_reinforcements_unnamed_token_name() {
    use crate::support::play::{cast, spend_colorless};

    let mut s = five_color_setup(&["Dwarven Reinforcements"]);
    cast(&mut s, "Dwarven Reinforcements");
    spend_colorless(&mut s);
    settle(&mut s);

    let creatures: Vec<_> = s.game().state.permanents.iter().flatten().collect();
    assert_eq!(creatures.len(), 2);
    for permanent in creatures {
        let token = &s.game().state[permanent.object];
        assert_eq!(token.kind(), managym::state::game_object::ObjectKind::Token);
        assert_eq!(token.subtypes, ["Dwarf", "Berserker"]);
        assert_eq!(token.name, "Dwarf Berserker Token");
    }
    // Prose says "token" once.
    let content = managym::cards::content_pack::default_content_pack();
    assert_eq!(
        content.token_noun("token.dwarf_berserker"),
        "Dwarf Berserker token"
    );
    assert_eq!(content.token_noun("token.boo"), "Boo token");
}

#[test]
fn cr_613_7a_rune_keeps_its_flying_grant_after_the_hammer_reattaches() {
    rune_keeps_its_flying_grant_after_hammer_reattaches(false);
}

#[test]
fn cr_613_7a_rune_keeps_its_flying_grant_in_a_lower_slot() {
    rune_keeps_its_flying_grant_after_hammer_reattaches(true);
}

fn rune_keeps_its_flying_grant_after_hammer_reattaches(invert_slots: bool) {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, hand, keywords, observed, permanent_named},
        play::{cast, equip_hammer, settle, spend_colorless},
    };
    use managym::state::{card::Keyword, game_object::Target};

    let mut s = five_color_setup(&[
        "Rune of Flight",
        "Colossus Hammer",
        "Spectral Sailor",
        "Gray Ogre",
    ]);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let sailor = s.force_permanent_on_battlefield(0, "Spectral Sailor");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    equip_hammer(&mut s, hammer, sailor);
    assert!(!keywords(&s, sailor).has(Keyword::Flying));
    assert_eq!(observed(&s, sailor).power, 11);

    s.set_player_mana_pool(0, "1U");
    let hand_before = hand(&s, 0).len();
    cast(&mut s, "Rune of Flight");
    assert!(s.choose_target(Target::Permanent(hammer)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    assert!(keywords(&s, sailor).has(Keyword::Flying));

    let hammer = if invert_slots {
        // Battlefield slots are append-only. Permute the fixture's storage
        // without changing its appearances, attachments or timestamps.
        let rune = permanent_named(&s, "Rune of Flight");
        let rune_object = card_of(&s, rune);
        let hammer_object = card_of(&s, hammer);
        let state = &mut s.game_mut().state;
        state.permanents.swap(rune.0, hammer.0);
        state.object_to_permanent[rune_object.slot()] = Some(hammer);
        state.object_to_permanent[hammer_object.slot()] = Some(rune);
        assert!(hammer.0 < rune.0);
        rune
    } else {
        hammer
    };
    equip_hammer(&mut s, hammer, ogre);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert_eq!(observed(&s, ogre).power, 12);
    assert_eq!(observed(&s, sailor).power, 1);
}

#[test]
fn rune_grants_flying_directly_to_an_enchanted_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{cast, settle, spend_colorless},
    };
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Rune of Flight", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Rune of Flight");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
}

#[test]
fn koma_remains_on_stack_when_a_counterspell_draws_its_card() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, resolve_top},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};
    let mut s = five_color_setup(&["Koma, Cosmos Serpent", "Sublime Epiphany"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let koma = force_new_card_in_hand(&mut s, 0, "Koma, Cosmos Serpent");
    cast_card(&mut s, koma);
    let koma = top_spell(&s).object;
    let epiphany = force_new_card_in_hand(&mut s, 1, "Sublime Epiphany");
    s.set_player_mana_pool(1, "4UU");
    s.pass_priority();
    cast_card(&mut s, epiphany);
    crate::support::play::choose_mode(&mut s, 0);
    crate::support::play::choose_mode(&mut s, 4);
    assert!(s.choose_target(Target::StackSpell(koma)));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let hand = s.zone_size(1, ZoneType::Hand);
    resolve_top(&mut s);
    s.assert_zone_size(1, ZoneType::Hand, hand + 1);
    assert_eq!(top_spell(&s).object, koma);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Koma, Cosmos Serpent")
            .len(),
        1
    );
}

#[test]
fn koma_locks_mana_abilities_of_a_tapped_permanent_but_keeps_its_static_and_trigger() {
    use crate::support::{game::clear_summoning_sickness, inspect::permanent};
    use managym::state::{
        ability::{Ability, Actor, Effect, TriggerCondition, TurnStep},
        card::ActivatedAbilityDefinition,
        mana::Mana,
    };

    let mut s = five_color_setup(&["Koma, Cosmos Serpent", "Elvish Archdruid", "Llanowar Elves"]);
    let koma = s.force_permanent_on_battlefield(0, "Koma, Cosmos Serpent");
    let elves = s.force_permanent_on_battlefield(0, "Elvish Archdruid");
    let other = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let object = permanent(&s, elves).object;
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::add_mana(Mana::parse("G"))],
            ..Default::default()
        });
    s.game_mut().state[object].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: None,
        program: vec![Effect::gain_life(1)].into(),
    }];
    clear_summoning_sickness(&mut s, elves);
    s.game_mut().state.permanents[elves]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().create_token("token.komas_coil", PlayerId(0));
    assert!(offers_ability(&mut s, elves, 1));
    activate(&mut s, koma, 0);
    assert!(s.choose_target(Target::Permanent(elves)));
    settle(&mut s);
    assert!(!offers_ability(&mut s, elves, 1));
    assert_eq!(s.game().characteristics(other).power, 2);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn rune_of_flight_waits_for_its_vehicle_to_crew_and_cannot_enter_on_an_illegal_target() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, hand, keywords, zone_of},
        play::{activate, cast_card, pay_rest, select_card, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Rune of Flight",
        "Cultivator's Caravan",
        "Hill Giant",
        "Disenchant",
    ]);
    let caravan = s.force_permanent_on_battlefield(0, "Cultivator's Caravan");
    let pilot = s.force_permanent_on_battlefield(0, "Hill Giant");
    let rune = force_new_card_in_hand(&mut s, 0, "Rune of Flight");
    let disenchant = force_new_card_in_hand(&mut s, 1, "Disenchant");
    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, rune);
    assert!(s.choose_target(Target::Permanent(caravan)));
    pay_rest(&mut s);
    let before = hand(&s, 0).len();
    let mut illegal = s.clone();
    illegal.pass_priority();
    illegal.set_player_mana_pool(1, "1W");
    cast_card(&mut illegal, disenchant);
    assert!(illegal.choose_target(Target::Permanent(caravan)));
    pay_rest(&mut illegal);
    settle(&mut illegal);
    assert_eq!(zone_of(&illegal, rune), Some(ZoneType::Graveyard));
    assert_eq!(hand(&illegal, 0).len(), before, "no entry trigger");

    settle(&mut s);
    assert_eq!(zone_of(&s, rune), Some(ZoneType::Battlefield));
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert!(!s.game().characteristics(caravan).is_creature());
    assert!(!keywords(&s, caravan).has(Keyword::Flying));
    activate(&mut s, caravan, 1);
    let pilot = card_of(&s, pilot);
    select_card(&mut s, pilot);
    pay_rest(&mut s);
    settle(&mut s);
    assert!(s.game().characteristics(caravan).is_creature());
    assert!(keywords(&s, caravan).has(Keyword::Flying));
}

/// Varragoth's boast needs an attack by Varragoth itself, once per turn; the
/// targeted player searches their own library and the chosen card ends on top.
#[test]
fn varragoth_boasts_only_after_attacking_and_tutors_for_the_target() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{can_activate, library_card, library_top},
        play::{attack_with, select_card},
    };

    let mut s = five_color_setup(&["Varragoth, Bloodsky Sire", "Gray Ogre", "Craw Wurm"]);
    let varragoth = s.force_permanent_on_battlefield(0, "Varragoth, Bloodsky Sire");
    let _bystander = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, varragoth);
    s.set_player_mana_pool(0, "20BB");
    assert!(!can_activate(&s, varragoth), "boast before attacking");

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, varragoth);
    settle(&mut s);
    s.set_player_mana_pool(0, "20BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, varragoth));
    activate(&mut s, varragoth, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // Boast costs {1}; pay it with the floating colorless.
    crate::support::play::spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    let wurm = library_card(&s, 1, "Craw Wurm");
    select_card(&mut s, wurm);
    settle(&mut s);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        s.game().state[library_top(&s, 1)].name,
        "Craw Wurm",
        "the opponent's chosen card is on top of their library"
    );
    assert!(!can_activate(&s, varragoth), "once each turn");
}

/// Another creature attacking does not enable Varragoth's boast; only Varragoth
/// itself having attacked this turn does.
#[test]
fn varragoth_boast_stays_off_when_only_another_creature_attacked() {
    use crate::support::{
        game::clear_summoning_sickness, inspect::can_activate, play::attack_with,
    };

    let mut s = five_color_setup(&["Varragoth, Bloodsky Sire", "Gray Ogre"]);
    let varragoth = s.force_permanent_on_battlefield(0, "Varragoth, Bloodsky Sire");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, varragoth);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    s.set_player_mana_pool(0, "20BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, varragoth));
}

/// Boast is once per turn per permanent, even across an additional combat
/// phase: Varragoth attacks in both combats but boasts only once.
#[test]
fn varragoth_boasts_once_across_an_additional_combat() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::can_activate,
        play::{attack_with_group, select_card, spend_colorless},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&["Varragoth, Bloodsky Sire", "Aurelia, the Warleader"]);
    let varragoth = s.force_permanent_on_battlefield(0, "Varragoth, Bloodsky Sire");
    let aurelia = s.force_permanent_on_battlefield(0, "Aurelia, the Warleader");
    clear_summoning_sickness(&mut s, varragoth);
    clear_summoning_sickness(&mut s, aurelia);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[varragoth, aurelia]);
    settle(&mut s);
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
    s.set_player_mana_pool(0, "20BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, varragoth), "first combat boast");
    activate(&mut s, varragoth, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    let card = crate::support::inspect::library_card(&s, 1, "Varragoth, Bloodsky Sire");
    select_card(&mut s, card);
    settle(&mut s);

    s.advance_until(
        |sc| sc.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "the additional declare-attackers decision".into(),
    );
    attack_with_group(&mut s, &[varragoth, aurelia]);
    settle(&mut s);
    s.set_player_mana_pool(0, "20BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can_activate(&s, varragoth),
        "attacking again in the extra combat does not refresh boast"
    );
}

/// A token copy that enters attacking never was declared as an attacker, so
/// it cannot boast, while the declared original can.
#[test]
fn varragoth_copy_put_onto_the_battlefield_attacking_cannot_boast() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::can_activate,
        play::{attack_with_group, select_card},
    };
    use managym::flow::zones::TransformCause;

    let mut s = five_color_setup(&["Varragoth, Bloodsky Sire", "Runo Stromkirk"]);
    let varragoth = s.force_permanent_on_battlefield(0, "Varragoth, Bloodsky Sire");
    let runo = s.force_permanent_on_battlefield(0, "Runo Stromkirk");
    clear_summoning_sickness(&mut s, varragoth);
    clear_summoning_sickness(&mut s, runo);
    s.game_mut()
        .transform_permanent(runo, TransformCause::Instruction);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[varragoth, runo]);
    assert!(s.choose_target(Target::Permanent(varragoth)));
    crate::support::play::resolve_top(&mut s);
    // The legend rule sees the original and the copy; keep the copy.
    assert_eq!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::LegendRule
    );
    let original = crate::support::inspect::card_of(&s, varragoth);
    let kept = crate::support::inspect::offered_cards(&s)
        .into_iter()
        .find(|card| *card != original)
        .expect("the token copy is offered");
    select_card(&mut s, kept);
    settle(&mut s);
    s.set_player_mana_pool(0, "20BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    let copies = s.battlefield_permanents_named(0, "Varragoth, Bloodsky Sire");
    assert_eq!(copies.len(), 1, "only the copy survived the legend rule");
    let token = copies[0];
    assert!(
        !can_activate(&s, token),
        "a copy that entered attacking was never declared as an attacker"
    );
}

/// Boast tracks the permanent, not its controller: an opponent who gains
/// control of a Varragoth that already attacked this turn may boast with it.
#[test]
fn varragoth_that_already_attacked_boasts_for_its_new_controller() {
    use crate::support::{
        game::clear_summoning_sickness, inspect::can_activate, play::attack_with,
    };

    let mut s = five_color_setup(&["Varragoth, Bloodsky Sire", "Harmless Offering"]);
    let varragoth = s.force_permanent_on_battlefield(0, "Varragoth, Bloodsky Sire");
    clear_summoning_sickness(&mut s, varragoth);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, varragoth);
    settle(&mut s);
    s.advance_until(
        |sc| sc.current_phase() == managym::flow::turn::PhaseKind::PostcombatMain,
        "postcombat main".into(),
    );
    s.force_card_in_hand(0, "Harmless Offering");
    s.set_player_mana_pool(0, "2R");
    crate::support::play::cast(&mut s, "Harmless Offering");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(varragoth)));
    crate::support::play::resolve_top(&mut s);
    assert_eq!(
        s.game().state.permanents[varragoth]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(1)
    );
    s.set_player_mana_pool(1, "20BB");
    s.pass_priority();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, varragoth), "the new controller may boast");
}
