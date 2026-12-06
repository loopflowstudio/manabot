from pathlib import Path
p=Path("managym/cards/tests/cards/tla.rs")
s=p.read_text()

def before(fn, text):
 global s
 i=s.index("#[test]\nfn "+fn+"(")
 s=s[:i]+text.strip()+"\n\n"+s[i:]

def change(fn, old, new):
 global s
 i=s.index("fn "+fn+"(")
 j=s.find("\n#[test]",i)
 if j<0: j=len(s)
 block=s[i:j]
 assert old in block,(fn,old)
 s=s[:i]+block.replace(old,new,1)+s[j:]

before("heartless_act_removes_up_to_three_counters_of_chosen_kinds", """
#[test]
fn heartless_act_never_switches_modes_after_its_target_becomes_illegal() {
    for mode in [0, 1] {
        let mut s = five_color_unfunded_setup(&["Heartless Act", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, mode as i32);
        s.set_player_mana_pool(0, "1B");
        let spell = cast(&mut s, "Heartless Act");
        choose_mode(&mut s, mode);
        assert!(s.choose_target(Target::Permanent(ogre)));
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1 - mode as i32);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        assert_eq!(permanent_of(&s, card), Some(ogre));
        assert_eq!(counters(&s, ogre), 1 - mode as i32);
    }
}
""")

before("crashing_wave_for_zero_targets_nothing_and_places_no_counters", """
#[test]
fn crashing_wave_with_no_legal_targets_does_not_place_stun_counters() {
    let mut s = five_color_unfunded_setup(&["Crashing Wave", "Gray Ogre"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let already_tapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[already_tapped].as_mut().unwrap().tapped = true;
    s.set_player_mana_pool(0, "1UU");
    let wave = cast(&mut s, "Crashing Wave");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(target)));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let target_card = card_of(&s, target);
    move_card(&mut s, target_card, ZoneType::Graveyard);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&s, wave), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, already_tapped, CounterKind::Stun), 0);
}
""")

change("dai_li_targets_same_land_twice_then_drains_for_creatures_with_counters",
"""    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_life(1, 19);""",
"""    assert!(matches!(s.game().state.stack_objects.last(), Some(StackObject::TriggeredAbility(_))));
    set_counters(&mut s, agents, CounterKind::PlusOnePlusOne, 1);
    resolve_top(&mut s);
    s.assert_life(0, 22);
    s.assert_life(1, 18);""")
change("jet_entry_damage_and_death_choose_up_to_two_distinct_creatures",
"""    settle(&mut s);
    assert_eq!(s.game().state.permanents[other].as_ref().unwrap().damage, 2);""",
"""    assert!(matches!(s.game().state.stack_objects.last(), Some(StackObject::TriggeredAbility(_))));
    let late = s.force_permanent_on_battlefield(0, "Gnarled Professor");
    settle(&mut s);
    assert_eq!(permanent(&s, other).damage, 3);
    let late_card = card_of(&s, late);
    move_card(&mut s, late_card, ZoneType::Graveyard);""")

before("team_avatar_buffs_a_creature_attacking_alone", """
#[test]
fn team_avatar_locks_in_its_attack_bonus_on_resolution() {
    let mut s = five_color_unfunded_setup(&["Team Avatar", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Team Avatar");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    assert!(matches!(s.game().state.stack_objects.last(), Some(StackObject::TriggeredAbility(_))));
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(attacker).pt(), (4, 4));
    let helper = card_of(&s, helper);
    move_card(&mut s, helper, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(attacker).pt(), (4, 4));
}
""")

before("the_legend_of_kyoshi_draws_by_power_earthbends_by_hand_size_and_returns_as_avatar_kyoshi", """
#[test]
fn kyoshi_chapter_one_reads_greatest_power_at_resolution_and_draws_at_least_zero() {
    for power in [-1, 0, 3] {
        let mut s = five_color_unfunded_setup(&["The Legend of Kyoshi", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        put_onto_battlefield(&mut s, 0, "The Legend of Kyoshi");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(matches!(s.game().state.stack_objects.last(), Some(StackObject::TriggeredAbility(_))));
        let hand_before = s.zone_size(0, ZoneType::Hand);
        until_end_of_turn(&mut s, ogre, Modification::pump(power - 2, 0));
        resolve_top(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand) - hand_before, power.max(0) as usize);
    }
}
""")

before("dragonfly_swarm_ward_counters_an_opponents_ability_unless_paid", """
#[test]
fn kyoshi_island_plaza_still_searches_and_shuffles_with_zero_shrines() {
    let mut s = five_color_unfunded_setup(&["Kyoshi Island Plaza"]);
    let plaza = put_onto_battlefield(&mut s, 0, "Kyoshi Island Plaza");
    let card = card_of(&s, plaza);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(matches!(s.game().state.stack_objects.last(), Some(StackObject::TriggeredAbility(_))));
    move_card(&mut s, card, ZoneType::Graveyard);
    let before = library(&s, 0).to_vec();
    assert!(!s.game().state.turn.history[0].searched_library);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let after = library(&s, 0);
    assert!(s.game().state.turn.history[0].searched_library);
    assert_eq!(after.len(), before.len(), "no land left the library");
    assert_ne!(after, before, "the library was shuffled");
}
""")

before("iroh_tea_master_gives_a_permanent_away_for_a_grown_ally", """
#[test]
fn iroh_tea_master_targets_before_choosing_and_needs_both_targets() {
    for invalid in [None, Some("opponent"), Some("permanent")] {
        let mut s = five_color_unfunded_setup(&["Iroh, Tea Master", "Gray Ogre", "Crystal Barricade"]);
        s.force_permanent_on_battlefield(0, "Iroh, Tea Master");
        let gift = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let gift_card = card_of(&s, gift);
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert_eq!(offered_targets(&s), vec![Target::Player(PlayerId(1))]);
        target_opponent(&mut s);
        assert!(s.choose_target(Target::Permanent(gift)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        match invalid {
            Some("opponent") => {
                s.force_permanent_on_battlefield(1, "Crystal Barricade");
            }
            Some("permanent") => {
                move_card(&mut s, gift_card, ZoneType::Graveyard);
            }
            _ => {}
        }
        resolve_top(&mut s);
        if invalid.is_none() {
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority, "{invalid:?}");
        if invalid != Some("permanent") {
            assert_eq!(permanent(&s, gift).controller, PlayerId(0));
        }
        assert!(s.battlefield_permanents_named(0, "Ally Token").is_empty());
    }
}
""")

before("redirect_lightning_moves_a_spell_to_another_target", """
#[test]
fn redirect_lightning_rechecks_legal_replacements_without_changing_an_unreplaceable_target() {
    for legal_replacement in [false, true] {
        let mut s = five_color_unfunded_setup(&["Redirect Lightning", "Bilbo's Deadly Slice", "Gray Ogre"]);
        let original = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let replacement = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let illegal = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.set_player_mana_pool(0, "1BBR");
        cast(&mut s, "Bilbo's Deadly Slice");
        assert!(s.choose_target(Target::Permanent(original)));
        cast(&mut s, "Redirect Lightning");
        assert!(s.choose_target(Target::StackSpell(top_spell(&s).object)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(s.game().state.stack_objects[0].targets(), &[Target::Permanent(original)]);
        let original_card = card_of(&s, original);
        move_card(&mut s, original_card, ZoneType::Graveyard);
        for id in [illegal, replacement] {
            if id == illegal || !legal_replacement {
                until_end_of_turn(&mut s, id, Modification::GrantKeyword(Keyword::Hexproof));
            }
        }
        resolve_top(&mut s);
        if legal_replacement {
            assert_eq!(offered_targets(&s), vec![Target::Permanent(replacement)]);
            assert!(s.choose_target(Target::Permanent(replacement)));
        }
        let expected = if legal_replacement { replacement } else { original };
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(top_spell(&s).targets, vec![Target::Permanent(expected)]);
        settle(&mut s);
        assert_eq!(s.game().state.permanents[replacement].is_none(), legal_replacement);
        assert!(s.game().state.permanents[illegal].is_some());
    }
}

#[test]
fn redirect_lightning_counts_chosen_slots_not_distinct_or_still_legal_targets() {
    for repeated in [false, true] {
        let mut s = five_color_unfunded_setup(&["Redirect Lightning", "Dai Li Agents"]);
        let first = s.force_permanent_on_battlefield(0, "Forest");
        let second = s.force_permanent_on_battlefield(0, "Island");
        let redirect = move_to_hand(&mut s, "Redirect Lightning");
        s.set_player_mana_pool(0, "R");
        put_onto_battlefield(&mut s, 0, "Dai Li Agents");
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(first)));
        assert!(s.choose_target(Target::Permanent(if repeated { first } else { second })));
        assert_eq!(s.game().state.stack_objects.last().unwrap().targets().len(), 2);
        if !repeated {
            let second = card_of(&s, second);
            move_card(&mut s, second, ZoneType::Graveyard);
        }
        assert!(!castable(&mut s, redirect));
        settle(&mut s);
        assert_eq!(counters(&s, first), if repeated { 2 } else { 1 });
    }
}
""")
# Keep existing timing tests in their original place and make the response window explicit.
change("the_legend_of_yangchen_exiles_chosen_permanents_and_airbends_on_the_second_spell",
"""    target_opponent(&mut s);
    let (mine, theirs)""",
"""    assert_eq!(offered_targets(&s), vec![Target::Player(PlayerId(1))]);
    target_opponent(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let (mine, theirs)""")
change("the_rise_of_sozin_destroys_names_and_reanimates_as_fire_lord_sozin",
"""    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    // Every card name""",
"""    assert_eq!(offered_targets(&s), vec![Target::Player(PlayerId(1))]);
    target_opponent(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    // Every card name""")
p.write_text(s)
