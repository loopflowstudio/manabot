//! Tests for cards filed in `src/fut.rs`, in card order.

use crate::support::{
    game::{five_color_setup, move_to_hand, Scenario},
    inspect::{can_cast, can_play_land},
    play::{cast_card, cast_owned, settle},
};
use crate::support::{
    game::{plant_in_graveyard, until_end_of_turn},
    inspect::{counters_of, now, observed, permanent_of, tapped, zone_of},
    play::{enter_and_settle, play_land, tap_for_mana},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        card::SpellProfile,
        game_object::{ObjectId, PlayerId, Target},
        zone::ZoneType,
    },
};
use managym::{
    agent::action::ActionSpaceKind,
    state::{effect::Modification, game_object::PermanentId, mana::Mana, permanent::CounterKind},
};

fn on_opponents_upkeep(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Upkeep);
    until_my_priority(s);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
}

/// The active opponent receives priority after each resolution; pass it back.
fn until_my_priority(s: &mut Scenario) {
    while s.action_space().player != Some(PlayerId(0)) {
        s.pass_priority();
    }
}

/// The grant gives the next creature card flash timing and draws a card; a
/// noncreature spell leaves it in place, and the first creature cast ends it.
#[test]
fn scout_s_warning_grants_flash_to_exactly_the_next_creature_card() {
    let mut s = five_color_setup(&["Scout's Warning", "Gray Ogre", "Sol Ring", "Dryad Arbor"]);
    let first = move_to_hand(&mut s, "Gray Ogre");
    let second = move_to_hand(&mut s, "Gray Ogre");
    let ring = move_to_hand(&mut s, "Sol Ring");
    let arbor = move_to_hand(&mut s, "Dryad Arbor");
    on_opponents_upkeep(&mut s);
    assert!(!can_cast(&s, first));

    cast_owned(&mut s, "Scout's Warning");
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    until_my_priority(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    cast_owned(&mut s, "Scout's Warning");
    settle(&mut s);
    until_my_priority(&mut s);
    assert!(can_cast(&s, first) && can_cast(&s, second));
    assert!(!can_cast(&s, ring), "only creature cards gain flash");
    assert!(!can_play_land(&s, arbor));

    cast_card(&mut s, first);
    settle(&mut s);
    until_my_priority(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert!(
        !can_cast(&s, second),
        "the grant ended with the first creature cast"
    );
}

/// Casting a creature at ordinary timing still consumes the grant (CR 601.2i).
#[test]
fn scout_s_warning_is_consumed_by_a_creature_cast_at_sorcery_timing() {
    let mut s = five_color_setup(&["Scout's Warning", "Gray Ogre"]);
    let first = move_to_hand(&mut s, "Gray Ogre");
    let second = move_to_hand(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Scout's Warning");
    settle(&mut s);
    cast_card(&mut s, first);
    settle(&mut s);
    on_opponents_upkeep(&mut s);
    assert!(!can_cast(&s, second));
}

/// The grant lasts only this turn.
#[test]
fn scout_s_warning_ends_with_the_turn() {
    let mut s = five_color_setup(&["Scout's Warning", "Gray Ogre"]);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Scout's Warning");
    settle(&mut s);
    on_opponents_upkeep(&mut s);
    assert!(!can_cast(&s, ogre));
}

#[test]
fn rites_of_flourishing_draws_for_each_player_and_grants_a_land_play() {
    use crate::support::{
        inspect::has_action,
        play::{play_land, play_land_as, resolve_everything},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Rites of Flourishing"]);
    s.force_permanent_on_battlefield(0, "Rites of Flourishing");
    s.game_mut().scenario_refresh_priority().unwrap();
    play_land(&mut s, "Forest");
    play_land(&mut s, "Island");
    move_to_hand(&mut s, "Plains");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| matches!(a, Action::PlayLand { .. })));
    // The opponent's draw step: their turn-based draw and the additional one.
    let hand_before_draw = s.zone_size(1, ZoneType::Hand);
    s.advance_to_active_step(1, StepKind::Draw);
    let hand = s.zone_size(1, ZoneType::Hand);
    assert_eq!(hand, hand_before_draw + 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_everything(&mut s);
    s.assert_zone_size(1, ZoneType::Hand, hand + 1);
    s.advance_to_active_step(1, StepKind::Main);
    play_land_as(&mut s, 1, "Forest");
    play_land_as(&mut s, 1, "Island");
}

#[test]
fn printed_creature_thornweald_archer() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat(
        "Thornweald Archer",
        2,
        1,
        &[Keyword::Reach, Keyword::Deathtouch],
    );
}

#[test]
fn tarmogoyf_counts_distinct_types_across_both_graveyards() {
    use crate::support::game::{enter_battlefield, plant_in_graveyard};

    let mut s = five_color_setup(&["Tarmogoyf", "Traxos, Academy Guardian", "Lightning Bolt"]);
    let goyf = enter_battlefield(&mut s, "Tarmogoyf");
    assert_eq!(s.game().characteristics(goyf).pt(), (0, 1));
    for player in [0, 1] {
        plant_in_graveyard(&mut s, player, "Traxos, Academy Guardian");
        assert_eq!(s.game().characteristics(goyf).pt(), (2, 3));
    }
    plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    assert_eq!(s.game().characteristics(goyf).pt(), (3, 4));
}

#[test]
fn tarmogoyf_counts_itself_in_an_otherwise_creatureless_graveyard() {
    use crate::support::{
        game::{move_card, plant_in_graveyard},
        inspect::{library_card, now},
        play::spend_colorless,
    };

    let mut s = five_color_setup(&["Tarmogoyf"]);
    plant_in_graveyard(&mut s, 1, "Forest");
    let goyf = library_card(&s, 0, "Tarmogoyf");
    assert_eq!(s.game().object_pt(goyf), (1, 2));
    let goyf = move_card(&mut s, goyf, ZoneType::Hand);
    assert_eq!(s.game().object_pt(goyf), (1, 2));
    cast_card(&mut s, goyf);
    spend_colorless(&mut s);
    let goyf = now(&s, goyf);
    assert_eq!(s.game().object_pt(goyf), (1, 2));
    settle(&mut s);
    let goyf = move_card(&mut s, goyf, ZoneType::Exile);
    assert_eq!(s.game().object_pt(goyf), (1, 2));
    let goyf = move_card(&mut s, goyf, ZoneType::Graveyard);
    assert_eq!(s.game().object_pt(goyf), (2, 3));
}

#[test]
fn tarmogoyf_counts_kindred_and_battle_but_not_supertypes() {
    use crate::support::game::{enter_battlefield, plant_in_graveyard};
    use managym::state::card::{CardType, CardTypes};

    let mut s = five_color_setup(&[
        "Tarmogoyf",
        "Traxos, Academy Guardian",
        "Lightning Bolt",
        "Divination",
        "Rune of Flight",
        "Chandra, Torch of Defiance",
        "Gray Ogre",
    ]);
    let goyf = enter_battlefield(&mut s, "Tarmogoyf");
    for name in [
        "Traxos, Academy Guardian",
        "Lightning Bolt",
        "Divination",
        "Rune of Flight",
        "Chandra, Torch of Defiance",
        "Forest",
    ] {
        plant_in_graveyard(&mut s, 1, name);
    }
    assert_eq!(s.game().characteristics(goyf).pt(), (7, 8));
    // No built cards have these types. Use graveyard objects with only the
    // added type in question, and a snow supertype that must not add to the count.
    for (kind, power) in [(CardType::Kindred, 8), (CardType::Battle, 9)] {
        let object = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        let card = &mut s.game_mut().state[object];
        card.types = if kind == CardType::Kindred {
            CardTypes::new([CardType::Creature, kind])
        } else {
            CardTypes::new([kind])
        };
        card.supertypes.push("Snow".into());
        assert_eq!(s.game().characteristics(goyf).pt(), (power, power + 1));
    }
}

/// Lightning Bolt's 3 damage does not kill a 2/3 Tarmogoyf: the Bolt reaches
/// the graveyard as it finishes resolving, adding instant, and state-based
/// actions then see a 3/4 with 3 damage.
#[test]
fn tarmogoyf_survives_the_bolt_that_grows_it() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::card_of,
        play::{cast, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Tarmogoyf", "Divination", "Lightning Bolt"]);
    plant_in_graveyard(&mut s, 1, "Forest");
    plant_in_graveyard(&mut s, 1, "Divination");
    let goyf = s.force_permanent_on_battlefield(1, "Tarmogoyf");
    let goyf_card = card_of(&s, goyf);
    assert_eq!(s.game().characteristics(goyf).pt(), (2, 3));
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(goyf)));
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, bolt),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(
        crate::support::inspect::zone_of(&s, goyf_card),
        Some(ZoneType::Battlefield)
    );
    assert_eq!(s.game().characteristics(goyf).pt(), (3, 4));
}

#[test]
fn akroma_s_memorial_grants_abilities_to_its_controllers_creatures_and_detaches_sources() {
    use crate::support::{
        game::{move_card, move_from_library},
        inspect::{card_of, keywords, observed, offered_targets, permanent, permanent_of, zone_of},
        play::{activate_first, cast, offers_ability, resolve_top, spend_colorless},
    };
    use managym::state::{card::Keyword, game_object::Target};

    let mut s = five_color_setup(&[
        "Akroma's Memorial",
        "Embercleave",
        "Untamed Hunger",
        "Hill Giant",
        "Swiftfoot Boots",
        "Lightning Bolt",
        "Stab",
        "Unsummon",
        "Giant Growth",
        "Fleeting Flight",
        "Leyline Axe",
    ]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let other = s.force_permanent_on_battlefield(1, "Hill Giant");
    let boots = s.force_permanent_on_battlefield(0, "Swiftfoot Boots");
    let aura = s.force_permanent_on_battlefield(0, "Untamed Hunger");
    let creature = card_of(&s, giant);
    let aura_card = card_of(&s, aura);
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        creature,
    ));

    let equipment = cast(&mut s, "Embercleave");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_targets(&s), [Target::Permanent(giant)]);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    let equipment = permanent_of(&s, equipment).unwrap();
    assert_eq!(permanent(&s, equipment).attached_object(), Some(creature));

    let memorial = cast(&mut s, "Akroma's Memorial");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, equipment).attached_object(), None);
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
    let granted = [
        Keyword::Flying,
        Keyword::FirstStrike,
        Keyword::Vigilance,
        Keyword::Trample,
        Keyword::Haste,
    ];
    for keyword in granted {
        assert!(keywords(&s, giant).has(keyword));
        assert!(!keywords(&s, other).has(keyword));
        assert!(!keywords(&s, boots).has(keyword));
    }
    assert_eq!(observed(&s, giant).protection_from, ["black", "red"]);
    assert!(observed(&s, other).protection_from.is_empty());
    assert!(observed(&s, boots).protection_from.is_empty());

    for (name, allowed) in [
        ("Lightning Bolt", false),
        ("Stab", false),
        ("Unsummon", true),
        ("Giant Growth", true),
        ("Fleeting Flight", true),
    ] {
        let mut opponent = s.clone();
        let spell = move_from_library(&mut opponent, 1, name, ZoneType::Hand);
        opponent.pass_priority();
        cast_card(&mut opponent, spell);
        let targets = offered_targets(&opponent);
        assert!(targets.contains(&Target::Permanent(other)));
        assert_eq!(
            targets.contains(&Target::Permanent(giant)),
            allowed,
            "{name}"
        );
    }

    assert!(!offers_ability(&mut s, equipment, 0));
    let mut with_axe = s.clone();
    let axe = with_axe.force_permanent_on_battlefield(0, "Leyline Axe");
    activate_first(&mut with_axe, axe);
    assert_eq!(offered_targets(&with_axe), [Target::Permanent(giant)]);

    move_card(&mut s, memorial, ZoneType::Graveyard);
    assert!(observed(&s, giant).protection_from.is_empty());
    for keyword in granted {
        assert!(!keywords(&s, giant).has(keyword));
    }
}

#[test]
fn akroma_s_memorial_prevents_damage_and_blocks_from_black_and_red_sources() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{has_action, permanent},
        play::{attack_with, attack_with_group, cast, choose, pass_until, spend_colorless},
    };
    use managym::agent::action::{Action, ActionSpaceKind};

    let mut s = five_color_setup(&[
        "Akroma's Memorial",
        "Hill Giant",
        "Bear Cub",
        "Vampire Nighthawk",
        "Shivan Dragon",
        "Wind Drake",
        "Pyroclasm",
    ]);
    s.force_permanent_on_battlefield(0, "Akroma's Memorial");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let black = s.force_permanent_on_battlefield(1, "Vampire Nighthawk");
    let red = s.force_permanent_on_battlefield(1, "Shivan Dragon");
    let blue = s.force_permanent_on_battlefield(1, "Wind Drake");

    let mut burn = s.clone();
    cast(&mut burn, "Pyroclasm");
    spend_colorless(&mut burn);
    settle(&mut burn);
    assert_eq!(permanent(&burn, giant).damage, 0);
    assert_eq!(permanent(&burn, red).damage, 2);

    let mut attacking = s.clone();
    attacking.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut attacking, giant);
    pass_until(&mut attacking, ActionSpaceKind::DeclareBlocker);
    for (blocker, legal) in [(black, false), (red, false), (blue, true)] {
        assert_eq!(
            has_action(&attacking, |a| matches!(a, Action::DeclareBlocker {
                blocker: id, attacker: Some(target), ..
            } if *id == blocker && *target == giant)),
            legal,
        );
    }

    s.advance_to_active_step(1, StepKind::Main);
    for id in [black, red] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[black, red]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    for _ in 0..2 {
        choose(&mut s, |a| {
            matches!(a, Action::DeclareBlocker {
                blocker, attacker: Some(attacker), ..
            } if (*blocker, *attacker) == (giant, red) || (*blocker, *attacker) == (cub, black))
        });
    }
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(permanent(&s, giant).damage, 0);
    assert_eq!(permanent(&s, cub).damage, 0);
    assert_eq!(s.life(1), 20, "prevented lifelink damage gains no life");
}

#[test]
fn cr_113_12_petroglyphs_counts_abilities_and_not_continuous_effects() {
    use crate::support::{game::until_end_of_turn, inspect::card_of};
    use managym::state::{
        card::{Keyword, Keywords, Restriction, StaticAbility, StaticScope},
        effect::Modification,
        mana::Color,
    };

    let mut s = five_color_setup(&["Muraganda Petroglyphs", "Runeclaw Bear", "Pacifism"]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    s.force_permanent_on_battlefield(0, "Muraganda Petroglyphs");
    assert_eq!(s.game().characteristics(bear).pt(), (4, 4));
    for (modification, pt) in [
        (
            Modification::<managym::state::ability::EffectValue>::AddKeywords(Keywords::of(&[
                Keyword::Flying,
            ])),
            (2, 2),
        ),
        (Modification::SetColors([Color::Red].into()), (4, 4)),
        (
            Modification::Restriction(Restriction::CantBeBlocked),
            (4, 4),
        ),
    ] {
        let mut branch = s.clone();
        let aura = move_to_hand(&mut branch, "Pacifism");
        let definition = &mut branch.game_mut().state[aura];
        definition.statics = vec![match modification {
            Modification::Restriction(rule) => {
                StaticAbility::restriction(StaticScope::Attached, rule)
            }
            modification => {
                StaticAbility::continuous(StaticScope::Attached, None, vec![modification])
            }
        }];
        cast_card(&mut branch, aura);
        assert!(branch.choose_target(managym::state::game_object::Target::Permanent(bear)));
        settle(&mut branch);
        assert_eq!(branch.game().characteristics(bear).pt(), pt);
    }
    // Losing the granted ability immediately restores the bonus.
    until_end_of_turn(
        &mut s,
        bear,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
    assert_eq!(s.game().characteristics(bear).pt(), (2, 2));
    until_end_of_turn(&mut s, bear, Modification::LoseAllAbilities);
    assert_eq!(s.game().characteristics(bear).pt(), (4, 4));
    assert_eq!(s.game().state[card_of(&s, bear)].name, "Runeclaw Bear");
}

#[test]
fn cr_205_3c_dryad_arbor_has_distinct_land_and_creature_subtypes() {
    use crate::support::{
        game::move_card,
        inspect::can_activate,
        play::{play_land, tap_for_mana},
    };
    use managym::state::{mana::Color, player::ManaFloats};

    let mut s = five_color_setup(&["Dryad Arbor"]);
    let mut card = move_to_hand(&mut s, "Dryad Arbor");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, card));
    for zone in [
        ZoneType::Graveyard,
        ZoneType::Exile,
        ZoneType::Library,
        ZoneType::Hand,
    ] {
        card = move_card(&mut s, card, zone);
        let object = &s.game().state[card];
        assert_eq!(object.colors(), [Color::Green].into());
        assert!(object.mana_cost.is_none());
    }
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let arbor = play_land(&mut s, "Dryad Arbor");
    let view = s.game().characteristics(arbor);
    assert!(view.is_land() && view.is_creature());
    assert!(view.has_subtype("Forest"));
    assert_eq!(view.creature_types.listed(), ["Dryad"]);
    assert_eq!(view.colors, [Color::Green].into());
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.turn.lands_played, 1);
    assert!(!can_activate(&s, arbor));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    tap_for_mana(&mut s, arbor);
    assert!(crate::support::inspect::tapped(&s, arbor));
}

#[test]
fn zhao_changes_dryad_arbors_land_subtype_without_changing_its_creature_type_or_color() {
    use crate::support::{
        game::set_counters,
        play::{cast, play_land, spend_colorless},
    };
    use managym::state::{game_object::Target, mana::Color, permanent::CounterKind};

    let mut s = five_color_setup(&["Dryad Arbor", "Zhao, the Moon Slayer", "Serpentine Ambush"]);
    let arbor = play_land(&mut s, "Dryad Arbor");
    let zhao = s.force_permanent_on_battlefield(0, "Zhao, the Moon Slayer");
    set_counters(&mut s, zhao, CounterKind::Conqueror, 1);
    let view = s.game().characteristics(arbor);
    assert!(view.is_land() && view.is_creature());
    assert!(view.has_subtype("Mountain"));
    assert!(!view.has_subtype("Forest"));
    assert_eq!(view.creature_types.listed(), ["Dryad"]);
    assert_eq!(view.colors, [Color::Green].into());

    cast(&mut s, "Serpentine Ambush");
    assert!(s.choose_target(Target::Permanent(arbor)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(arbor).colors, [Color::Blue].into());
}

fn assert_land_play_rejected(s: &Scenario, object: ObjectId) {
    use managym::search_state::witness;

    assert!(!can_play_land(s, object));
    let mut game = s.game().clone();
    let actions = &mut game.action_space_mut().unwrap().actions;
    let index = actions.len();
    actions.push(Action::PlayLand {
        player: PlayerId(0),
        object,
        profile: SpellProfile::Front,
        route: None,
    });
    let before = witness(&game);
    assert_eq!(game.step(index).unwrap_err().0, "cannot play land now");
    assert_eq!(witness(&game), before);
}

#[test]
fn scout_s_warning_allows_dryad_arbor_outside_main_with_a_land_play_remaining() {
    use crate::support::play::{cast, command, play_land};
    use managym::search_state::witness;

    for (active_player, already_played) in [(1, false), (0, true), (0, false)] {
        let mut s = five_color_setup(&["Dryad Arbor", "Scout's Warning", "Gray Ogre"]);
        if already_played {
            play_land(&mut s, "Island");
        }
        let arbor = move_to_hand(&mut s, "Dryad Arbor");
        let forest = move_to_hand(&mut s, "Forest");
        let ogre = move_to_hand(&mut s, "Gray Ogre");
        s.advance_to_active_step(active_player, StepKind::End);
        until_my_priority(&mut s);
        assert!(!can_play_land(&s, arbor));
        s.set_player_mana_pool(0, "2WR");
        cast(&mut s, "Scout's Warning");
        settle(&mut s);
        until_my_priority(&mut s);
        assert!(can_cast(&s, ogre), "Scout's Warning granted flash");
        assert_land_play_rejected(&s, forest);
        if active_player != 0 || already_played {
            assert_land_play_rejected(&s, arbor);
            continue;
        }

        let root = s.snapshot();
        let (_, land_command) = command(
            &mut s,
            |action| matches!(action, Action::PlayLand { object, .. } if *object == arbor),
        );
        let mut restored = root.restore(Default::default()).unwrap();
        restored.step_semantic_command(&land_command).unwrap();
        assert_eq!(witness(restored.fixture_game_mut()), witness(s.game()));
        assert_eq!(s.battlefield_permanents_named(0, "Dryad Arbor").len(), 1);
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!(s.game().state.turn.lands_played, 1);
        assert!(!can_cast(&s, ogre), "playing Dryad Arbor spent the grant");
    }
}

#[test]
fn scout_s_warning_allows_dryad_arbor_with_a_spell_on_the_stack() {
    use crate::support::play::{play_land, spend_colorless};

    let mut s = five_color_setup(&["Dryad Arbor", "Scout's Warning", "Sol Ring", "Gray Ogre"]);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Scout's Warning");
    settle(&mut s);
    cast_owned(&mut s, "Sol Ring");
    spend_colorless(&mut s);
    let stack = s.game().state.stack_objects.clone();
    assert_eq!(stack.len(), 1);
    assert!(can_cast(&s, ogre));

    play_land(&mut s, "Dryad Arbor");
    assert_eq!(s.game().state.stack_objects, stack);
    assert_eq!(s.game().state.turn.lands_played, 1);
    assert!(!can_cast(&s, ogre));
}

#[test]
fn scout_s_warning_is_consumed_by_a_creature_land_at_sorcery_timing() {
    use crate::support::play::play_land;

    let mut s = five_color_setup(&["Dryad Arbor", "Scout's Warning", "Gray Ogre"]);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Scout's Warning");
    settle(&mut s);
    play_land(&mut s, "Dryad Arbor");
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre));
}

#[test]
fn high_fae_trickster_grants_flash_timing_only_to_spells() {
    let mut s = five_color_setup(&["High Fae Trickster", "Dryad Arbor", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "High Fae Trickster");
    let arbor = move_to_hand(&mut s, "Dryad Arbor");
    let forest = move_to_hand(&mut s, "Forest");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();

    assert!(can_cast(&s, ogre), "High Fae Trickster grants spell timing");
    assert_land_play_rejected(&s, arbor);
    assert_land_play_rejected(&s, forest);
}

/// Vanilla creatures on both sides and vanilla tokens get the bonus (XMage
/// `trueVanillaCardsTest`, `tokenTest`; Join the Dance stands in for Raise the
/// Alarm).
#[test]
fn muraganda_petroglyphs_pumps_every_vanilla_creature_and_token() {
    use crate::support::play::cast;
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Muraganda Petroglyphs", "Runeclaw Bear", "Join the Dance"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Muraganda Petroglyphs");
    for player in [0, 1] {
        let bear = s.force_permanent_on_battlefield(player, "Runeclaw Bear");
        assert_eq!(s.game().characteristics(bear).pt(), (4, 4));
    }
    cast(&mut s, "Join the Dance");
    settle(&mut s);
    let humans = s.battlefield_permanents_named(0, "Human Token");
    assert_eq!(humans.len(), 2);
    for human in humans {
        assert_eq!(s.game().characteristics(human).pt(), (3, 3));
    }
}

/// Any ability withholds the bonus, including one that works only from hand,
/// a granted keyword and the intrinsic mana ability of an animated basic land.
/// Removing abilities or imposing a restriction is different from granting one.
#[test]
fn muraganda_petroglyphs_withholds_the_bonus_from_creatures_with_any_ability() {
    use crate::support::{game::until_end_of_turn, inspect::card_of, play::cast};
    use managym::state::{
        card::CardType, effect::Modification, game_object::Target, player::ManaPayment,
    };

    let mut s = five_color_setup(&[
        "Muraganda Petroglyphs",
        "Runeclaw Bear",
        "Raging Goblin",
        "Witness Protection",
        "Untamed Hunger",
        "Pacifism",
        "Apex Witchstalker",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Muraganda Petroglyphs");

    // Ovinize's role: the haste creature loses all abilities and gets the bonus.
    let goblin = s.force_permanent_on_battlefield(1, "Raging Goblin");
    assert_eq!(s.game().characteristics(goblin).pt(), (1, 1));
    cast(&mut s, "Witness Protection");
    assert!(s.choose_target(Target::Permanent(goblin)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(goblin).pt(), (3, 3));

    // An off-battlefield ability still counts as an ability.
    let cycler = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let witchstalker = move_to_hand(&mut s, "Apex Witchstalker");
    let landcycling = s.game().state[witchstalker].activated_abilities.clone();
    let cycler_card = card_of(&s, cycler);
    s.game_mut().state[cycler_card].activated_abilities = landcycling;
    assert_eq!(s.game().characteristics(cycler).pt(), (2, 2));

    // One aura grants a keyword. The other imposes a restriction.
    for (aura, pt) in [("Untamed Hunger", (4, 3)), ("Pacifism", (4, 4))] {
        let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
        cast(&mut s, aura);
        assert!(s.choose_target(Target::Permanent(bear)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(bear).pt(), pt, "{aura}");
    }

    // CR 305.6. An animated basic land still has its mana ability.
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    until_end_of_turn(
        &mut s,
        forest,
        Modification::SetTypes {
            types: vec![CardType::Land, CardType::Creature],
            subtypes: vec!["Forest".into()],
        },
    );
    until_end_of_turn(
        &mut s,
        forest,
        Modification::SetBasePt {
            power: Some(3),
            toughness: Some(3),
        },
    );
    let view = s.game().characteristics(forest);
    assert!(view.is_creature() && view.has_subtype("Forest"));
    assert_eq!(view.pt(), (3, 3));
    until_end_of_turn(&mut s, forest, Modification::LoseAllAbilities);
    assert_eq!(s.game().characteristics(forest).pt(), (5, 5));
}

#[test]
fn muraganda_petroglyphs_loses_its_bonus_when_a_creature_gains_an_ability() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, permanent, zone_of},
        play::cast,
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    for (spell, mana, remove_enchantment) in
        [("Disenchant", "1W", true), ("Untamed Hunger", "2B", false)]
    {
        let mut s = five_color_unfunded_setup(&[
            "Muraganda Petroglyphs",
            "Runeclaw Bear",
            "Lightning Bolt",
            spell,
        ]);
        let glyphs = s.force_permanent_on_battlefield(0, "Muraganda Petroglyphs");
        let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
        let card = card_of(&s, bear);
        s.set_player_mana_pool(0, "R");
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Permanent(bear)));
        settle(&mut s);
        assert_eq!(permanent(&s, bear).damage, 3);

        s.set_player_mana_pool(0, mana);
        cast(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(if remove_enchantment {
            glyphs
        } else {
            bear
        })));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{spell}");
    }
}

/// Quicksilver Gargantuan's copy exception overwrites Tarmogoyf's
/// characteristic-defining ability, so the copy has no abilities and gets the
/// bonus while the original does not (XMage `cdaTest`, CR 707.9d).
#[test]
fn muraganda_petroglyphs_pumps_a_gargantuan_copy_of_tarmogoyf() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::permanent_of,
        play::{cast, resolve_top, spend_colorless},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[
        "Muraganda Petroglyphs",
        "Tarmogoyf",
        "Quicksilver Gargantuan",
        "Traxos, Academy Guardian",
        "Pacifism",
    ]);
    s.force_permanent_on_battlefield(0, "Muraganda Petroglyphs");
    plant_in_graveyard(&mut s, 0, "Traxos, Academy Guardian");
    plant_in_graveyard(&mut s, 0, "Pacifism");
    let goyf = s.force_permanent_on_battlefield(0, "Tarmogoyf");
    assert_eq!(s.game().characteristics(goyf).pt(), (3, 4));
    let gargantuan = cast(&mut s, "Quicksilver Gargantuan");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(goyf)));
    settle(&mut s);
    let copy = permanent_of(&s, gargantuan).unwrap();
    assert_eq!(s.game().characteristics(copy).name, "Tarmogoyf");
    assert_eq!(s.game().characteristics(copy).pt(), (9, 9));
    assert_eq!(s.game().characteristics(goyf).pt(), (3, 4));
}

#[test]
fn grove_of_the_burnwillows_gives_life_only_with_colored_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{activate, choose, settle},
    };
    use managym::agent::action::{Action, ActionSpaceKind};

    let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows"]);
    let colorless = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    let colored = s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    s.allow_priority_floats();
    activate(&mut s, colorless, 0);
    settle(&mut s);
    s.assert_life(1, 20);
    activate(&mut s, colored, 1);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    }
    s.assert_life(1, 21);
    s.assert_life(0, 20);
}

#[test]
fn grove_of_the_burnwillows_pays_a_spell_and_the_opponent_gains_once() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast, pay_rest, settle},
    };

    let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows", "Gray Ogre"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    }
    cast(&mut s, "Gray Ogre");
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    s.assert_life(1, 21);
}

/// Paying with Grove waits for nothing: the opponent's trigger goes on the
/// stack above the spell, and a life gain replacement changes the amount.
#[test]
fn grove_of_the_burnwillows_life_gain_triggers_and_is_replaced() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast, pay_rest, settle},
    };

    for (observer, life, counters) in [("Aerith Gainsborough", 21, 1), ("Angel of Vitality", 22, 0)]
    {
        let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows", "Gray Ogre", observer]);
        let observer = s.force_permanent_on_battlefield(1, observer);
        for _ in 0..3 {
            s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
        }
        cast(&mut s, "Gray Ogre");
        pay_rest(&mut s);
        s.assert_life(1, life);
        assert_eq!(s.game().state.stack_objects.len(), 1 + counters as usize);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
        s.assert_life(1, life);
        assert_eq!(
            s.game().state.permanents[observer]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne),
            counters
        );
    }
}

/// A seat that asks for every mana tap may still spend a Grove on mana the
/// spell can't use.
#[test]
fn grove_of_the_burnwillows_surplus_colorless_is_offered_with_mana_floats() {
    use crate::support::{game::five_color_unfunded_setup, play::cast};
    use managym::agent::action::Action;

    let mut s = five_color_unfunded_setup(&["Grove of the Burnwillows", "Llanowar Elves"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Grove of the Burnwillows");
    }
    s.allow_priority_floats();
    cast(&mut s, "Llanowar Elves");
    for index in 0..2 {
        assert!(s.action_space().actions.iter().any(|action| matches!(
            action,
            Action::ActivateAbility { ability_index, .. } if *ability_index == index
        )));
    }
}

const MAGUS: &str = "Magus of the Moon";

fn magus_board(names: &[&str]) -> (Scenario, PermanentId) {
    let mut all = vec![MAGUS];
    all.extend(names);
    let mut s = five_color_setup(&all);
    let magus = s.force_permanent_on_battlefield(0, MAGUS);
    (s, magus)
}

fn land_subtypes(s: &Scenario, id: PermanentId) -> Vec<String> {
    let view = s.game().characteristics(id);
    view.subtypes.iter().cloned().collect()
}

/// Oracle rulings (2021-03-19): nonbasic lands lose their land types and
/// abilities and gain Mountain and "{T}: Add {R}"; names and supertypes
/// stay, and no land becomes basic.
#[test]
fn magus_of_the_moon_makes_every_nonbasic_land_a_mountain() {
    let (mut s, _) = magus_board(&["Dark Depths", "Echoing Deeps"]);
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    let deeps = s.force_permanent_on_battlefield(0, "Echoing Deeps");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    for land in [depths, deeps] {
        assert_eq!(land_subtypes(&s, land), ["Mountain"]);
    }
    assert_eq!(land_subtypes(&s, forest), ["Forest"]);
    let view = s.game().characteristics(depths);
    assert!(view.abilities_lost);
    assert_eq!(view.name, "Dark Depths");
    let printed = &s.game().state[crate::support::inspect::card_of(&s, depths)];
    assert_eq!(printed.supertypes, ["Legendary", "Snow"]);
    s.set_player_mana_pool(0, "0");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, deeps);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("R")
    );
}

/// Oracle rulings (2021-03-19): a nonbasic land loses "enters tapped",
/// "enters with", "as it enters" and "when it enters" before they apply.
#[test]
fn magus_of_the_moon_strips_entry_abilities_before_they_apply() {
    let (mut s, _) = magus_board(&["Bloodfell Caves", "Dark Depths", "Echoing Deeps"]);
    let life = s.life(0);
    let caves = enter_and_settle(&mut s, "Bloodfell Caves");
    let caves = permanent_of(&s, caves).unwrap();
    assert!(!tapped(&s, caves));
    assert_eq!(s.life(0), life);
    let depths = enter_and_settle(&mut s, "Dark Depths");
    let id = permanent_of(&s, depths).unwrap();
    assert_eq!(counters_of(&s, id, CounterKind::Ice), 0);
    assert_eq!(
        zone_of(&s, now(&s, depths)),
        Some(ZoneType::Battlefield),
        "no ability watches for the last ice counter"
    );
    plant_in_graveyard(&mut s, 1, "Dark Depths");
    let deeps = play_land(&mut s, "Echoing Deeps");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(!tapped(&s, deeps));
    assert_eq!(s.game().characteristics(deeps).name, "Echoing Deeps");
}

/// Oracle ruling (2021-03-19): land types are set before abilities are
/// removed, so a Magus without abilities still makes Mountains.
#[test]
fn magus_of_the_moon_keeps_setting_types_without_its_abilities() {
    let (mut s, magus) = magus_board(&["Dark Depths"]);
    let depths = s.force_permanent_on_battlefield(0, "Dark Depths");
    until_end_of_turn(&mut s, magus, Modification::LoseAllAbilities);
    assert!(s.game().characteristics(magus).abilities_lost);
    assert_eq!(land_subtypes(&s, depths), ["Mountain"]);
    let card = crate::support::inspect::card_of(&s, magus);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    assert!(land_subtypes(&s, depths).is_empty());
}

/// A land that lost its abilities still lists the Mountain ability it has
/// (CR 305.6), in Academy's details and in observations.
#[test]
fn magus_of_the_moon_lands_list_their_mountain_ability() {
    let (mut s, magus) = magus_board(&["Dark Depths"]);
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let listed = |s: &Scenario, id: PermanentId| {
        let public = s.game().state.permanents[id].as_ref().unwrap().id.0;
        s.game().permanent_details(PlayerId(0))[&public]
            .remaining_activated_abilities
            .iter()
            .map(|a| (a.label.clone(), a.granted, a.source.clone()))
            .collect::<Vec<_>>()
    };
    let mountain = [("{T}: Add {R}".to_string(), true, Some(MAGUS.to_string()))];
    assert_eq!(listed(&s, depths), mountain);
    assert_eq!(
        observed(&s, depths).remaining_activated_abilities,
        ["{T}: Add {R}"]
    );
    assert!(listed(&s, forest).is_empty());
    assert!(observed(&s, forest)
        .remaining_activated_abilities
        .is_empty());

    until_end_of_turn(&mut s, magus, Modification::LoseAllAbilities);
    assert!(listed(&s, magus).is_empty(), "nothing survives on Magus");
    assert_eq!(listed(&s, depths), mountain);

    let card = crate::support::inspect::card_of(&s, magus);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    assert!(listed(&s, depths).is_empty());
}

/// Imprisoned in the Moon removes the Mountain ability and grants its own.
#[test]
fn imprisoned_in_the_moon_on_a_magus_land_leaves_only_colorless() {
    let (mut s, _) = magus_board(&["Imprisoned in the Moon", "Dark Depths"]);
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    crate::support::play::cast(&mut s, "Imprisoned in the Moon");
    assert!(s.choose_target(Target::Permanent(depths)));
    settle(&mut s);
    assert_eq!(
        observed(&s, depths).remaining_activated_abilities,
        ["{T}: Add {C}"]
    );
}

/// Venser's enter trigger returns a spell from the stack to its owner's hand.
#[test]
fn venser_bounces_a_spell_on_the_stack() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{top_spell, zone_of},
        play::{cast, resolve_top},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };
    let mut s = response_priority_setup(&["Lightning Bolt", "Venser, Shaper Savant"]);
    s.game_mut().skip_trivial = false;
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let bolt = top_spell(&s).object;
    cast(&mut s, "Venser, Shaper Savant");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::StackSpell(bolt)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
}

/// Venser bounces a permanent to its owner's hand.
#[test]
fn venser_bounces_a_permanent() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast_card, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Venser, Shaper Savant", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_object = s.game().permanent_object(ogre).unwrap();
    let venser = force_new_card_in_hand(&mut s, 0, "Venser, Shaper Savant");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2UU");
    cast_card(&mut s, venser);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, crate::support::inspect::now(&s, ogre_object)),
        Some(ZoneType::Hand)
    );
}

/// CR 702.34a: a flashback spell returned to hand is exiled instead.
#[test]
fn venser_bouncing_a_flashback_spell_exiles_it() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, plant_in_graveyard},
        inspect::{now, top_spell, zone_of},
        play::{cast_card, resolve_top},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Venser, Shaper Savant", "Think Twice"]);
    let twice = plant_in_graveyard(&mut s, 0, "Think Twice");
    let venser = force_new_card_in_hand(&mut s, 0, "Venser, Shaper Savant");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2U");
    let twice_now = now(&s, twice);
    cast_card(&mut s, twice_now);
    // Flashback payment asks which mana to spend.
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
        crate::support::play::choose_mode(&mut s, 0);
    }
    let spell = top_spell(&s).object;
    s.set_player_mana_pool(0, "2UU");
    cast_card(&mut s, venser);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::StackSpell(spell)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, now(&s, twice)), Some(ZoneType::Exile));
}
