//! Tests for cards filed in `src/war.rs`, in card order.

use crate::support::{
    game::{five_color_setup, until_end_of_turn},
    inspect::permanent_named,
    play::{
        activate_first, play_and_settle, select_card, settle, settle_targeting_opponent,
        spend_colorless, target_opponent,
    },
};
use managym::state::{
    card::{Keyword, Keywords},
    effect::Modification,
};

#[test]
fn mayhem_keeps_granted_lifelink_after_it_is_sacrificed() {
    let mut s = five_color_setup(&["Mayhem Devil", "Weaponize the Monsters"]);
    let object = play_and_settle(&mut s, "Mayhem Devil");
    play_and_settle(&mut s, "Weaponize the Monsters");
    let devil = permanent_named(&s, "Mayhem Devil");
    // Model a resolved until-end-of-turn grant before the sacrifice.
    until_end_of_turn(
        &mut s,
        devil,
        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
    );
    let weapon = permanent_named(&s, "Weaponize the Monsters");
    activate_first(&mut s, weapon);
    target_opponent(&mut s);
    select_card(&mut s, object);
    spend_colorless(&mut s);
    settle_targeting_opponent(&mut s);
    assert_eq!(s.game().state.players[0].life, 21);
    assert_eq!(s.game().state.players[1].life, 17);
}

#[test]
fn mayhem_devil_triggers_above_a_paid_spell_even_when_it_was_the_sacrifice() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{cast, resolve_top},
    };
    use managym::state::{game_object::PlayerId, stack_object::StackObject, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Mayhem Devil", "Altar's Reap"]);
    let devil = s.force_permanent_on_battlefield(0, "Mayhem Devil");
    let devil = card_of(&s, devil);
    s.set_player_mana_pool(0, "1B");
    let reap = cast(&mut s, "Altar's Reap");
    select_card(&mut s, devil);
    assert_eq!(zone_of(&s, devil), Some(ZoneType::Graveyard));
    target_opponent(&mut s);
    assert!(matches!(s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::TriggeredAbility(trigger)] if trigger.controller == PlayerId(0)));
    resolve_top(&mut s);
    s.assert_life(1, 19);
    assert_eq!(zone_of(&s, reap), Some(ZoneType::Stack));
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
}

#[test]
fn mayhem_devils_controller_targets_after_the_opponent_sacrifices_during_resolution() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{cast, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Mayhem Devil",
        "Tribute to Hunger",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Mayhem Devil");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = card_of(&s, ogre);
    s.set_player_mana_pool(0, "2B");
    let tribute = cast(&mut s, "Tribute to Hunger");
    target_opponent(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    select_card(&mut s, ogre);
    assert_eq!(zone_of(&s, tribute), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    s.assert_life(0, 22);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    target_opponent(&mut s);
    resolve_top(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn mayhem_devil_does_not_trigger_for_the_legend_rule() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast, resolve_top},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["Mayhem Devil", "Thalia, Guardian of Thraben"]);
    s.force_permanent_on_battlefield(0, "Mayhem Devil");
    s.force_permanent_on_battlefield(0, "Thalia, Guardian of Thraben");
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Thalia, Guardian of Thraben");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    s.step_action(0);
    assert_eq!(
        s.battlefield_permanents_named(0, "Thalia, Guardian of Thraben")
            .len(),
        1
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn mayhem_devil_any_target_includes_battles_but_not_ordinary_artifacts() {
    use crate::support::{
        game::set_counters,
        inspect::{card_of, offered_targets_with_aliases},
        play::{activate, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::{CardType, CardTypes},
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };

    let mut s = five_color_setup(&[
        "Mayhem Devil",
        "Gray Ogre",
        "Ajani, Caller of the Pride",
        "Sol Ring",
    ]);
    let devil = s.force_permanent_on_battlefield(0, "Mayhem Devil");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, walker, CounterKind::Loyalty, 3);
    let artifact = s.force_permanent_on_battlefield(1, "Sol Ring");

    // The catalog has no battle yet. Set up one with defense to exercise the
    // same target and damage path without requiring a battle's siege ability.
    let battle = s.force_permanent_on_battlefield(1, "Island");
    let card = card_of(&s, battle);
    s.game_mut().state[card].types = CardTypes::new([CardType::Battle]);
    set_counters(&mut s, battle, CounterKind::Defense, 3);

    let food = s
        .game_mut()
        .create_token("token.food", PlayerId(0))
        .unwrap();
    activate(&mut s, food, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let offered = offered_targets_with_aliases(&s);
    for target in [
        Target::Player(PlayerId(0)),
        Target::Player(PlayerId(1)),
        Target::Permanent(devil),
        Target::Permanent(ogre),
        Target::Permanent(walker),
        Target::Permanent(battle),
    ] {
        assert!(offered.contains(&target), "{target:?}");
    }
    assert!(!offered.contains(&Target::Permanent(artifact)));
    assert!(s.choose_target(Target::Permanent(battle)));
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::counters_of(&s, battle, CounterKind::Defense),
        2
    );
}

#[test]
fn liliana_dreadhorde_general_loyalty_abilities() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        inspect::{card_of, counters_of},
        play::{activate, choose, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            card::{CardType, CardTypes},
            game_object::PlayerId,
            permanent::CounterKind,
            zone::ZoneType,
        },
    };

    // +1 creates a 2/2 black Zombie; -4 makes each player sacrifice 2 creatures and triggers Liliana's draw.
    let mut s = five_color_setup(&["Liliana, Dreadhorde General", "Gray Ogre"]);
    let liliana = enter_battlefield(&mut s, "Liliana, Dreadhorde General");
    assert_eq!(counters_of(&s, liliana, CounterKind::Loyalty), 6);
    activate(&mut s, liliana, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, liliana, CounterKind::Loyalty), 7);
    let zombies = s.battlefield_permanents_named(0, "Zombie Token");
    assert_eq!(zombies.len(), 1);
    assert_eq!(s.game().characteristics(zombies[0]).pt(), (2, 2));

    let own_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let _opp_a = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let _opp_b = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let hand_before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    activate(&mut s, liliana, 1);
    settle(&mut s);
    // Both players had exactly 2 creatures, so all 4 were sacrificed; Liliana triggers twice for own 2 creatures.
    assert!(s.game().state.permanents[own_ogre].is_none());
    assert!(s.battlefield_permanents_named(0, "Zombie Token").is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand_before + 2,
        "drew one card for each own creature that died"
    );

    // -9 with all six permanent types and a permanent that can count for two.
    let mut s = five_color_setup(&[
        "Liliana, Dreadhorde General",
        "Gray Ogre",
        "Hill Giant",
        "Prophetic Prism",
        "Sol Ring",
        "Way of the Mentor",
        "Way of the Warlord",
        "Ajani, Caller of the Pride",
        "Chandra, Flameshaper",
    ]);
    let liliana = enter_battlefield(&mut s, "Liliana, Dreadhorde General");
    set_counters(&mut s, liliana, CounterKind::Loyalty, 10);
    // Opponent controls 30 permanents: 10 Artifact Creature tokens, 6 Creatures (4 Ogres + 2 Giants),
    // 5 Artifacts, 4 Lands, 2 Enchantments, 2 legendary Planeswalkers, and a Battle.
    let boulders: Vec<_> = (0..10)
        .map(|_| {
            s.game_mut()
                .create_token("token.ballistic_boulder", PlayerId(1))
                .unwrap()
        })
        .collect();
    let mut creatures = Vec::new();
    for _ in 0..4 {
        creatures.push(s.force_permanent_on_battlefield(1, "Gray Ogre"));
    }
    for _ in 0..2 {
        creatures.push(s.force_permanent_on_battlefield(1, "Hill Giant"));
    }
    for _ in 0..4 {
        s.force_permanent_on_battlefield(1, "Prophetic Prism");
    }
    s.force_permanent_on_battlefield(1, "Sol Ring");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(1, "Plains");
    }
    let battle = s.force_permanent_on_battlefield(1, "Island");
    let battle_card = card_of(&s, battle);
    s.game_mut().state[battle_card].types = CardTypes::new([CardType::Battle]);
    set_counters(&mut s, battle, CounterKind::Defense, 3);
    s.force_permanent_on_battlefield(1, "Way of the Mentor");
    s.force_permanent_on_battlefield(1, "Way of the Warlord");
    let pw1 = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, pw1, CounterKind::Loyalty, 4);
    let pw2 = s.force_permanent_on_battlefield(1, "Chandra, Flameshaper");
    set_counters(&mut s, pw2, CounterKind::Loyalty, 6);
    assert_eq!(
        s.game()
            .state
            .zones
            .size(ZoneType::Battlefield, PlayerId(1)),
        30
    );
    activate(&mut s, liliana, 2);
    // Pass priority to resolve -9.
    while s.action_space().kind == ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.zone_size(1, ZoneType::Battlefield), 30);
    // 1. Artifact choice: 10 Artifact Creatures + 5 Artifacts = 15 choices, folded into 3 canonical offers (Boulder, Prism, Sol Ring).
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        crate::support::inspect::offered_cards_with_aliases(&s).len(),
        15
    );
    assert_eq!(s.action_space().actions.len(), 3);
    let kept_boulder = boulders[0];
    let kept_boulder_card = card_of(&s, kept_boulder);
    select_card(&mut s, kept_boulder_card);
    // 2. Battle: the only choice can be folded.
    if crate::support::inspect::offered_cards_with_aliases(&s) == [battle_card] {
        select_card(&mut s, battle_card);
    }
    // 3. Creature choice: 10 Artifact Creatures + 6 Creatures = 16 choices, folded into 4 canonical offers (remembered Boulder, other Boulders, Ogres, Giants); choose an Ogre so both boulder & ogre are kept!
    assert_eq!(
        crate::support::inspect::offered_cards_with_aliases(&s).len(),
        16
    );
    assert_eq!(s.action_space().actions.len(), 4);
    let mut same = s.clone();
    select_card(&mut same, kept_boulder_card);
    settle(&mut same);
    assert!(same.game().state.permanents[kept_boulder].is_some());
    assert_eq!(same.zone_size(1, ZoneType::Battlefield), 5);
    let kept_ogre = creatures[0];
    let kept_ogre_card = card_of(&s, kept_ogre);
    select_card(&mut s, kept_ogre_card);
    // 4. Enchantment: 2 choices.
    assert_eq!(s.action_space().actions.len(), 2);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    // 5. Land: four identical Plains fold into one canonical offer.
    assert_eq!(
        crate::support::inspect::offered_cards_with_aliases(&s).len(),
        4
    );
    assert_eq!(s.action_space().actions.len(), 1);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    // 6. Planeswalker: 2 choices.
    assert_eq!(s.zone_size(1, ZoneType::Battlefield), 30);
    assert_eq!(s.action_space().actions.len(), 2);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[kept_boulder].is_some());
    assert!(s.game().state.permanents[kept_ogre].is_some());
    assert!(s.game().state.permanents[battle].is_some());
    assert_eq!(
        s.game()
            .state
            .zones
            .size(ZoneType::Battlefield, PlayerId(1)),
        6,
        "kept one of each permanent type, with no extra choice for legendary"
    );
}

#[test]
fn liliana_observes_her_own_death_and_the_rest_of_the_sacrifice_batch() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{card_of, hand},
        play::{activate, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::CardType, effect::Modification, game_object::PlayerId, permanent::CounterKind,
            zone::ZoneType,
        },
    };

    for animated in [false, true] {
        let mut s = five_color_setup(&[
            "Liliana, Dreadhorde General",
            "Gray Ogre",
            "Hill Giant",
            "Craw Wurm",
        ]);
        let liliana = s.force_permanent_on_battlefield(0, "Liliana, Dreadhorde General");
        crate::support::game::set_counters(&mut s, liliana, CounterKind::Loyalty, 6);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
        let their_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let mut to_sacrifice = vec![if animated { liliana } else { giant }, ogre, their_ogre];
        let mut their_wurm = None;
        if animated {
            to_sacrifice.push(s.force_permanent_on_battlefield(1, "Hill Giant"));
            their_wurm = Some(s.force_permanent_on_battlefield(1, "Craw Wurm"));
            until_end_of_turn(
                &mut s,
                liliana,
                Modification::AddTypes(vec![CardType::Creature]),
            );
            until_end_of_turn(
                &mut s,
                liliana,
                Modification::SetBasePt {
                    power: Some(3),
                    toughness: Some(3),
                },
            );
        }
        let cards: Vec<_> = to_sacrifice.iter().map(|&id| card_of(&s, id)).collect();
        let opening = hand(&s, 0).len();
        activate(&mut s, liliana, 1);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        for card in &cards[..2] {
            select_card(&mut s, *card);
        }
        if animated {
            assert_eq!(s.action_space().player, Some(PlayerId(1)));
            assert!(to_sacrifice
                .iter()
                .all(|id| s.game().state.permanents[*id].is_some()));
            for card in &cards[2..] {
                select_card(&mut s, *card);
            }
        }
        settle(&mut s);
        assert!(to_sacrifice
            .iter()
            .all(|id| s.game().state.permanents[*id].is_none()));
        assert!(s.game().state.permanents[wurm].is_some());
        assert_eq!(s.game().state.permanents[liliana].is_some(), !animated);
        if let Some(id) = their_wurm {
            assert!(s.game().state.permanents[id].is_some());
        }
        assert_eq!(
            s.zone_size(1, ZoneType::Graveyard),
            if animated { 2 } else { 1 }
        );
        assert_eq!(hand(&s, 0).len(), opening + 2);
    }
}

#[test]
fn foundations_stack_copy_bolt_bend_changes_one_target_at_its_actual_cost() {
    use crate::support::{
        inspect::{now, offered_targets, zone_of},
        play::{cast, resolve_top, settle},
    };
    use managym::agent::action::Action;
    use managym::state::{
        game_object::{PlayerId, Target},
        player::ManaPayment,
        stack_object::StackObject,
        zone::ZoneType,
    };
    for ferocious in [false, true] {
        let mut s = five_color_setup(&[
            "Bolt Bend",
            "Bite Down",
            "Lightning Bolt",
            "Gray Ogre",
            "Shivan Dragon",
            "Unsummon",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let dragon = ferocious.then(|| s.force_permanent_on_battlefield(0, "Shivan Dragon"));
        let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let bite = cast(&mut s, "Bite Down");
        assert!(s.choose_target(Target::Permanent(ours)));
        assert!(s.choose_target(Target::Permanent(theirs)));
        let bolt = cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        cast(&mut s, "Bolt Bend");
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert!(s
            .action_space()
            .actions
            .iter()
            .all(|a| !matches!(a, Action::PassPriority { .. })));
        assert!(!offered_targets(&s).contains(&Target::StackSpell(now(&s, bite))));
        assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
        let Some(StackObject::Spell(bend)) = s.game().state.stack_objects.last() else {
            panic!("expected Bolt Bend")
        };
        assert_eq!(bend.spent.total(), if ferocious { 1 } else { 4 });
        assert_eq!(bend.answers.chosen, [Target::StackSpell(now(&s, bolt))]);
        if let Some(dragon) = dragon {
            let bounce = cast(&mut s, "Unsummon");
            assert!(s.choose_target(Target::Permanent(dragon)));
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, bounce), Some(ZoneType::Graveyard));
            assert!(s.game().state.permanents[dragon].is_none());
            // A resolved response doesn't reopen payment or change what was paid.
            assert_eq!(crate::support::inspect::top_spell(&s).spent.total(), 1);
        }
        resolve_top(&mut s);
        assert!(!offered_targets(&s).contains(&Target::Player(PlayerId(0))));
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!((s.life(0), s.life(1)), (20, 17));
    }
}

#[test]
fn finale_of_revelation_draws_x_and_at_ten_shuffles_untaps_up_to_five_and_exiles() {
    use crate::support::{
        game::{force_lands, plant_in_graveyard},
        inspect::{card_of, hand, zone_of},
        play::{cast, choose, choose_mode, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{player::ManaPayment, zone::ZoneType},
    };

    // X = 2: draw 2, exile Finale, graveyard untouched.
    let mut s = five_color_setup(&["Finale of Revelation", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let dead = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let before = hand(&s, 0).len();
    let finale = cast(&mut s, "Finale of Revelation");
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    assert_eq!(zone_of(&s, dead), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, finale), Some(ZoneType::Exile));
    assert!(!s
        .game()
        .has_no_maximum_hand_size_effect(managym::state::game_object::PlayerId(0)));

    // X = 10: shuffle graveyard, draw 10, untap up to 5 lands, no max hand size, exile Finale.
    let mut s = five_color_setup(&["Finale of Revelation", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "10UU");
    let dead = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    force_lands(&mut s, 0, "Island", 6);
    let lands = s.battlefield_permanents_named(0, "Island");
    for &land in &lands {
        s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
    }
    let before = hand(&s, 0).len();
    let finale = cast(&mut s, "Finale of Revelation");
    choose_mode(&mut s, 10);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    for &land in &lands[..5] {
        let card = card_of(&s, land);
        select_card(&mut s, card);
    }
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 10);
    assert_ne!(zone_of(&s, dead), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, finale), Some(ZoneType::Exile));
    assert_eq!(s.untapped_permanents_named(0, "Island"), 5);
    assert!(s
        .game()
        .has_no_maximum_hand_size_effect(managym::state::game_object::PlayerId(0)));
}

#[test]
fn paradise_druid_has_hexproof_until_it_taps_for_any_color() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, move_from_library},
        inspect::{keywords, offered_targets, tapped},
        play::{cast_card, choose_mode},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, mana::Mana, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Paradise Druid", "Stab", "Bear Cub"]);
    s.allow_priority_floats();
    let druid = s.force_permanent_on_battlefield(0, "Paradise Druid");
    clear_summoning_sickness(&mut s, druid);
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let stab = move_from_library(&mut s, 1, "Stab", ZoneType::Hand);
    s.set_player_mana_pool(1, "B");
    let targets = |mut s: crate::support::game::Scenario| {
        s.pass_priority();
        cast_card(&mut s, stab);
        offered_targets(&s)
    };
    assert!(keywords(&s, druid).has(Keyword::Hexproof));
    assert_eq!(targets(s.clone()), [Target::Permanent(cub)]);

    activate_first(&mut s, druid);
    assert_eq!(s.action_space().actions.len(), 5);
    for (mode, color) in ["W", "U", "B", "R", "G"].into_iter().enumerate() {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        assert_eq!(branch.game().state.players[0].mana_pool, Mana::parse(color));
        assert!(tapped(&branch, druid));
        assert!(!keywords(&branch, druid).has(Keyword::Hexproof));
        assert!(targets(branch.clone()).contains(&Target::Permanent(druid)));
        branch.advance_to_active_step(1, StepKind::Upkeep);
        branch.advance_to_active_step(0, StepKind::Upkeep);
        assert!(!tapped(&branch, druid));
        assert!(keywords(&branch, druid).has(Keyword::Hexproof));
    }
}

#[test]
fn bolt_bend_counts_target_slots_and_keeps_a_target_with_no_replacement() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, now, offered_targets, top_spell, zone_of},
        play::{cast, choose_mode, resolve_top, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};

    for repeated in [false, true] {
        let mut s = five_color_setup(&[
            "Azula Always Lies",
            "Gray Ogre",
            "Hill Giant",
            "Bolt Bend",
            "Lightning Bolt",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let second = s.force_permanent_on_battlefield(1, "Hill Giant");
        let azula = cast(&mut s, "Azula Always Lies");
        choose_mode(&mut s, 0);
        choose_mode(&mut s, 1);
        assert!(s.choose_target(Target::Permanent(first)));
        assert!(s.choose_target(Target::Permanent(if repeated { first } else { second })));
        if !repeated {
            let card = card_of(&s, first);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        let bolt = cast(&mut s, "Lightning Bolt");
        crate::support::play::target_opponent(&mut s);
        cast(&mut s, "Bolt Bend");
        assert!(offered_targets(&s).contains(&Target::StackSpell(now(&s, bolt))));
        assert!(!offered_targets(&s).contains(&Target::StackSpell(now(&s, azula))));
    }

    let mut s = five_color_setup(&["Gray Ogre", "Essence Scatter", "Bolt Bend"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let creature = cast(&mut s, "Gray Ogre");
    let creature_spell = Target::StackSpell(top_spell(&s).object);
    let scatter = cast(&mut s, "Essence Scatter");
    assert!(s.choose_target(creature_spell));
    cast(&mut s, "Bolt Bend");
    assert!(s.choose_target(Target::StackSpell(now(&s, scatter))));
    resolve_top(&mut s);
    assert_eq!(top_spell(&s).answers.chosen, [creature_spell]);
    settle(&mut s);
    assert_eq!(zone_of(&s, creature), Some(ZoneType::Graveyard));
}

/// Dovin's Veto counters a noncreature spell.
#[test]
fn dovins_veto_counters_a_noncreature_spell() {
    use crate::support::{
        game::five_color_setup,
        inspect::zone_of,
        play::{cast_owned, settle},
    };
    use managym::state::{game_object::PlayerId, target::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Dovin's Veto", "Lightning Bolt"]);
    let bolt = cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    cast_owned(&mut s, "Dovin's Veto");
    assert!(s.choose_target(Target::StackSpell(bolt)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    s.assert_life(1, 20);
}

/// A counterspell may target Dovin's Veto; Veto isn't countered and still
/// counters its own target.
#[test]
fn dovins_veto_survives_a_counterspell_and_still_counters() {
    use crate::support::{
        game::five_color_setup,
        inspect::zone_of,
        play::{cast_owned, settle},
    };
    use managym::state::{game_object::PlayerId, target::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Dovin's Veto", "Lightning Bolt", "Counterspell"]);
    let bolt = cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let veto = cast_owned(&mut s, "Dovin's Veto");
    assert!(s.choose_target(Target::StackSpell(bolt)));
    cast_owned(&mut s, "Counterspell");
    assert!(s.choose_target(Target::StackSpell(veto)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    s.assert_life(1, 20);
}

/// Dovin's Veto targets only noncreature spells: with only a creature spell
/// on the stack it cannot be cast, and with a noncreature spell it can.
#[test]
fn dovins_veto_cannot_target_a_creature_spell() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast, castable, spend_colorless},
    };
    for (spell, ok) in [("Gray Ogre", false), ("Lightning Bolt", true)] {
        let mut s = five_color_setup(&["Dovin's Veto", spell]);
        let veto = force_new_card_in_hand(&mut s, 0, "Dovin's Veto");
        cast(&mut s, spell);
        spend_colorless(&mut s);
        if ok {
            s.choose_target(managym::state::target::Target::Player(
                managym::state::game_object::PlayerId(1),
            ));
        }
        assert_eq!(castable(&mut s, veto), ok, "{spell}");
    }
}

/// Narset's Reversal copies the spell, returns the original to its owner's
/// hand (CR 608.2c), and only then lets its controller choose new targets.
#[test]
fn narsets_reversal_copies_returns_the_original_then_retargets_the_copy() {
    use crate::support::{
        inspect::{now, offered_targets, zone_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        player::ManaPayment,
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Lightning Bolt", "Narset's Reversal"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    cast(&mut s, "Narset's Reversal");
    assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
    assert!(offered_targets(&s).contains(&Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (20, 17));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
}

/// Massacre Girl's entry kills the 1/1, whose death starts the chain that
/// shrinks and kills the 2/2 next; Massacre Girl herself is never shrunk.
#[test]
fn massacre_girl_chain_kills_staggered_creatures_but_spares_herself() {
    let mut s = five_color_setup(&["Massacre Girl", "Llanowar Elves", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    play_and_settle(&mut s, "Massacre Girl");
    assert!(s
        .battlefield_permanents_named(1, "Llanowar Elves")
        .is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Massacre Girl").len(), 1);
}

/// Massacre Girl's entry shrink and delayed trigger affect only creatures on
/// the battlefield when each resolves; a later arrival keeps its size.
#[test]
fn massacre_girl_shrinks_only_creatures_present_when_it_resolves() {
    let mut s = five_color_setup(&["Massacre Girl", "Hill Giant"]);
    let early = s.force_permanent_on_battlefield(1, "Hill Giant");
    play_and_settle(&mut s, "Massacre Girl");
    let late = s.force_permanent_on_battlefield(1, "Hill Giant");
    assert_eq!(s.game().characteristics(early).pt(), (2, 2));
    assert_eq!(s.game().characteristics(late).pt(), (3, 3));
}

/// Two creatures dying at once trigger the delayed ability twice.
#[test]
fn massacre_girl_triggers_once_per_simultaneous_death() {
    let mut s = five_color_setup(&["Massacre Girl", "Llanowar Elves", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let _ = elves;
    play_and_settle(&mut s, "Massacre Girl");
    assert!(s
        .battlefield_permanents_named(1, "Llanowar Elves")
        .is_empty());
    assert!(s.game().state.permanents[giant].is_none());
}

/// Once the entry trigger is on the stack, removing Massacre Girl does not stop
/// the delayed trigger it creates; deaths while it is still on the stack are
/// not seen by that delayed trigger.
#[test]
fn massacre_girl_delayed_trigger_outlives_her_and_ignores_deaths_before_it_exists() {
    use crate::support::{game::enters_battlefield_with_triggers, play::stack_departures};
    use managym::state::zone::ZoneType;
    // Girl leaves in response: the 1/1 still dies to the shrink and the delayed trigger shrinks the Giant again.
    let mut s = five_color_setup(&["Massacre Girl", "Llanowar Elves", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let girl = enters_battlefield_with_triggers(&mut s, 0, "Massacre Girl");
    stack_departures(&mut s);
    let object = s.game().state.permanents[girl].as_ref().unwrap().object;
    s.game_mut().move_object(object, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));

    // A creature dying while the entry trigger is on the stack triggers nothing.
    let mut s = five_color_setup(&["Massacre Girl", "Llanowar Elves", "Hill Giant"]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    enters_battlefield_with_triggers(&mut s, 0, "Massacre Girl");
    stack_departures(&mut s);
    let object = s.game().state.permanents[elves].as_ref().unwrap().object;
    s.game_mut().move_object(object, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().characteristics(giant).pt(), (2, 2));
}

/// Narset's Reversal copies any instant or sorcery, not just one with targets:
/// the copy of Divination draws for Narset's controller and the original
/// returns to hand.
#[test]
fn narsets_reversal_copies_a_spell_without_targets() {
    use crate::support::{
        inspect::{now, zone_of},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    let mut s = five_color_setup(&["Divination", "Narset's Reversal"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let divination = cast(&mut s, "Divination");
    cast(&mut s, "Narset's Reversal");
    assert!(s.choose_target(Target::StackSpell(now(&s, divination))));
    let hand_before = crate::support::inspect::hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(zone_of(&s, divination), Some(ZoneType::Hand));
    // The copy drew two and the original came back.
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand_before + 3);
}

/// Narset's Reversal's copy of an X spell has the original's X, so a Crackle
/// with Power cast for X=1 is copied for the same five damage.
#[test]
fn narsets_reversal_copy_keeps_the_original_x() {
    use crate::support::{
        inspect::now,
        play::{cast, cast_owned, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::ActionType,
        state::game_object::{PlayerId, Target},
    };
    let mut s = five_color_setup(&["Crackle with Power", "Narset's Reversal"]);
    s.set_player_mana_pool(0, "RRRRR");
    let crackle = cast_owned(&mut s, "Crackle with Power");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    s.set_player_mana_pool(0, "UUR");
    cast(&mut s, "Narset's Reversal");
    assert!(s.choose_target(Target::StackSpell(now(&s, crackle))));
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(s.life(1), 15);
}

/// A copy of a modal spell keeps the original's mode: Narset's Reversal's copy
/// of Emerald Charm's third mode asks only for that mode's targets.
#[test]
fn narsets_reversal_copy_of_a_modal_spell_keeps_the_mode() {
    use crate::support::{
        inspect::now,
        play::{cast, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::ActionType,
        state::{game_object::Target, stack_object::StackObject},
    };
    let mut s = five_color_setup(&["Emerald Charm", "Narset's Reversal", "Serra Angel"]);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    s.set_player_mana_pool(0, "G");
    let charm = cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(angel)));
    s.set_player_mana_pool(0, "UUR");
    cast(&mut s, "Narset's Reversal");
    assert!(s.choose_target(Target::StackSpell(now(&s, charm))));
    resolve_top(&mut s);
    s.take_action_by_type(ActionType::DeclineChoice);
    let copies: Vec<_> = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter_map(|object| match object {
            StackObject::Spell(spell) => Some(spell.chosen_modes.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(copies, [vec![2]]);
}

/// CR 704.5e: a copy of a spell returned to its owner's hand ceases to exist
/// instead of staying in the hand.
#[test]
fn narsets_reversal_returning_a_copy_makes_it_cease_to_exist() {
    use crate::support::{
        inspect::{hand, now, zone_of},
        play::{cast, resolve_top},
    };
    use managym::agent::action::ActionType;
    use managym::state::{
        game_object::{PlayerId, Target},
        stack_object::StackObject,
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Lightning Bolt", "Fork", "Narset's Reversal"]);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let bolt = s.game().state.stack_objects.last().unwrap().as_target();
    cast(&mut s, "Fork");
    assert!(s.choose_target(bolt));
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    let StackObject::Spell(fork_copy) = s.game().state.stack_objects.last().unwrap().clone() else {
        panic!("expected Fork's copy on the stack");
    };
    cast(&mut s, "Narset's Reversal");
    let hand_before = hand(&s, 0).len();
    assert!(s.choose_target(Target::StackSpell(now(&s, fork_copy.object))));
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(hand(&s, 0).len(), hand_before);
    assert_ne!(zone_of(&s, fork_copy.object), Some(ZoneType::Hand));
}

/// Bolas's Citadel casts the top card for life equal to its mana value, and
/// the next top card becomes available once the first is on the stack.
#[test]
fn bolass_citadel_casts_the_top_card_paying_life_and_drains_with_ten_permanents() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{can_cast, library_top},
        play::{activate_first, cast_card, settle},
    };
    use managym::state::game_object::{PlayerId, Target};

    let mut s = five_color_unfunded_setup(&[
        "Bolas's Citadel",
        "Shock",
        "Lightning Bolt",
        "Gray Ogre",
        "Hill Giant",
        "Craw Wurm",
        "Forest",
    ]);
    let citadel = s.force_permanent_on_battlefield(0, "Bolas's Citadel");
    let [shock, bolt] = pin_top(&mut s, &["Shock", "Lightning Bolt"])
        .try_into()
        .unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, shock));
    assert!(!can_cast(&s, bolt));
    let life = s.life(0);
    cast_card(&mut s, shock);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(
        s.life(0),
        life - 1,
        "pays life equal to mana value, no mana"
    );
    assert_eq!(library_top(&s, 0), bolt);

    // Ten nonland permanents, including the Citadel itself, pay for the drain.
    for name in ["Gray Ogre", "Hill Giant", "Craw Wurm"] {
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, name);
        }
    }
    s.force_permanent_on_battlefield(0, "Forest");
    let foe = s.life(1);
    activate_first(&mut s, citadel);
    for _ in 0..10 {
        if s.life(1) < foe {
            break;
        }
        crate::support::play::settle(&mut s);
    }
    assert_eq!(s.life(1), foe - 10);
}

/// CR 118.9a: a spell cast "rather than pay its mana cost" by Bolas's Citadel
/// cannot also use an alternative cost, so casting Ragavan from the library
/// never offers Dash, though casting it from hand does.
#[test]
fn bolass_citadel_cast_offers_no_alternative_cost() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, pin_top},
        play::cast_card,
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["Bolas's Citadel", "Ragavan, Nimble Pilferer"]);
    s.force_permanent_on_battlefield(0, "Bolas's Citadel");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "5RRR");
    let hand = force_new_card_in_hand(&mut s, 0, "Ragavan, Nimble Pilferer");
    cast_card(&mut s, hand);
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::PayOrNot,
        "Dash from hand"
    );

    let mut s = five_color_unfunded_setup(&["Bolas's Citadel", "Ragavan, Nimble Pilferer"]);
    s.force_permanent_on_battlefield(0, "Bolas's Citadel");
    let [top] = pin_top(&mut s, &["Ragavan, Nimble Pilferer"])
        .try_into()
        .unwrap();
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "5RRR");
    cast_card(&mut s, top);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::PayOrNot,
        "no Dash from library"
    );
}

/// Cards cast from the library with Bolas's Citadel keep their timing: with a
/// spell on the stack the top creature is not castable but a top instant is.
#[test]
fn bolass_citadel_cast_keeps_the_top_card_timing() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, pin_top},
        play::{cast_card, castable},
    };

    let mut s = five_color_unfunded_setup(&["Bolas's Citadel", "Gray Ogre", "Shock"]);
    s.force_permanent_on_battlefield(0, "Bolas's Citadel");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    let [ogre] = pin_top(&mut s, &["Gray Ogre"]).try_into().unwrap();
    assert!(
        castable(&mut s, ogre),
        "creature on own main phase, empty stack"
    );
    let pending = force_new_card_in_hand(&mut s, 0, "Shock");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, pending);
    assert!(s.choose_target(managym::state::game_object::Target::Player(
        managym::state::game_object::PlayerId(1)
    )));
    assert!(
        !castable(&mut s, ogre),
        "creature with a spell on the stack"
    );
    let [shock] = pin_top(&mut s, &["Shock"]).try_into().unwrap();
    assert!(castable(&mut s, shock), "instant with a spell on the stack");
}

/// Bolas's Citadel may be one of the ten permanents sacrificed to pay for its
/// own drain ability.
#[test]
fn bolass_citadel_sacrifices_itself_to_pay_its_own_cost() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate_first, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s =
        five_color_unfunded_setup(&["Bolas's Citadel", "Gray Ogre", "Hill Giant", "Craw Wurm"]);
    let citadel = s.force_permanent_on_battlefield(0, "Bolas's Citadel");
    for name in ["Gray Ogre", "Hill Giant", "Craw Wurm"] {
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, name);
        }
    }
    let card = card_of(&s, citadel);
    let foe = s.life(1);
    activate_first(&mut s, citadel);
    for _ in 0..10 {
        if s.life(1) < foe {
            break;
        }
        settle(&mut s);
    }
    assert_eq!(s.life(1), foe - 10);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}
