//! Tests for cards filed in `src/gtc.rs`, in card order.

use crate::support::play::tapped_dual_land_pays_either_color;
use crate::support::{
    game::{five_color_setup, set_counters, until_end_of_turn, Scenario},
    inspect::{counters_of, tapped},
    play::{activate, resolve_top, settle},
};
use managym::agent::action::ActionSpaceKind;
use managym::state::{
    effect::Modification,
    game_object::{PermanentId, Target},
    permanent::CounterKind,
};

/// Gatecrash's five Guildgates enter tapped, do nothing else as they
/// enter, are Gates and pay either of their two colors, and no other.
#[test]
fn guildgates_enter_tapped_and_supply_either_color() {
    for (name, colors) in [
        ("Boros Guildgate", "RW"),
        ("Dimir Guildgate", "UB"),
        ("Gruul Guildgate", "RG"),
        ("Orzhov Guildgate", "WB"),
        ("Simic Guildgate", "GU"),
    ] {
        tapped_dual_land_pays_either_color(name, colors, |s, land| {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert!(s.game().state.stack_objects.is_empty());
            assert_eq!(s.game().characteristics(land).subtypes, ["Gate"]);
        });
    }
}

/// Consuming Aberration is as large as its opponents' graveyards, in every
/// zone. Each spell its controller casts has each opponent reveal until a
/// land and put every revealed card into their graveyard at once.
#[test]
fn consuming_aberration_mills_opponents_until_a_land_and_grows() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, pin_top, plant_in_graveyard},
        inspect::zone_of,
        play::{cast_card, settle},
    };
    use managym::{
        experience::{PlayerId as Seat, PresentationKind},
        flow::turn::StepKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Consuming Aberration", "Gray Ogre"]);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "3R");
    let aberration = s.force_permanent_on_battlefield(1, "Consuming Aberration");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    assert_eq!(s.game().characteristics(aberration).pt(), (1, 1));
    let revealed = pin_top(&mut s, &["Gray Ogre", "Gray Ogre", "Plains", "Island"]);
    let graveyard = s.game().state.zones.size(ZoneType::Graveyard, PlayerId(0));
    let spell = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    s.game_mut().enable_presentation();
    cast_card(&mut s, spell);
    settle(&mut s);
    for object in &revealed[..3] {
        assert_eq!(zone_of(&s, *object), Some(ZoneType::Graveyard));
    }
    assert_eq!(zone_of(&s, revealed[3]), Some(ZoneType::Library));
    let facts = s.game().presentation_facts(PlayerId(1));
    let milled: Vec<_> = facts
        .iter()
        .flat_map(|fact| &fact.lines)
        .filter_map(|line| match &line.kind {
            PresentationKind::Milled { player, objects } => {
                assert_eq!(*player, Seat(0));
                let [object] = objects.as_slice() else {
                    panic!("expected a fact for one card");
                };
                let key = format!("{}:{}", object.entity, object.incarnation);
                Some(line.labels.objects[&key].as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(milled, ["Gray Ogre", "Gray Ogre", "Plains"]);
    let graveyard = graveyard + 3;
    assert_eq!(
        s.game().state.zones.size(ZoneType::Graveyard, PlayerId(0)),
        graveyard
    );
    let side = graveyard as i32;
    assert_eq!(s.game().characteristics(aberration).pt(), (side, side));
    let in_hand = force_new_card_in_hand(&mut s, 1, "Consuming Aberration");
    assert_eq!(s.game().object_pt(in_hand), (side, side));
    for zone in [ZoneType::Library, ZoneType::Graveyard, ZoneType::Exile] {
        let mut branch = s.clone();
        let object = crate::support::game::move_card(&mut branch, in_hand, zone);
        assert_eq!(branch.game().object_pt(object), (side, side));
    }
}

#[test]
fn consuming_aberration_mill_keeps_known_cards_below_the_revealed_prefix() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, pin_top},
        play::{cast_card, settle},
    };
    let mut s = five_color_setup(&["Consuming Aberration", "Gray Ogre"]);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(1, "3R");
    s.force_permanent_on_battlefield(1, "Consuming Aberration");
    let revealed = pin_top(&mut s, &["Gray Ogre", "Gray Ogre", "Plains", "Island"]);
    let island = s.game().state[revealed[3]].definition_id;
    s.game_mut().state.players[0]
        .known_library
        .public
        .insert(3, island);
    let spell = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].known_library.public.get(&0),
        Some(&island),
        "the Island stays known after three cards leave above it"
    );
}

#[test]
fn consuming_aberration_reveals_the_whole_library_if_it_contains_no_land() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, move_card},
        inspect::zone_of,
        play::{cast_card, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};
    let mut s = five_color_setup(&["Consuming Aberration", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Consuming Aberration");
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(1))
        .to_vec();
    let (lands, creatures) = library
        .into_iter()
        .partition::<Vec<_>, _>(|&id| s.game().state[id].types.is_land());
    assert!(!creatures.is_empty());
    for card in lands {
        move_card(&mut s, card, ZoneType::Exile);
    }
    let second = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(1))
        .iter()
        .rev()
        .nth(1)
        .copied()
        .unwrap();
    let remembered = s.game().state[second].definition_id;
    s.game_mut().state.players[1]
        .known_library
        .public
        .insert(1, remembered);
    let spell = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Library), 0);
    assert!(s.game().state.players[1].known_library.is_empty());
    for card in creatures {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
}

#[test]
fn aurelia_first_declaration_tracks_each_appearance() {
    use crate::assert_raid;
    use crate::support::game::five_color_setup;
    use crate::support::game::move_card;
    use crate::support::inspect::card_of;
    use crate::support::inspect::permanent_of;
    use crate::support::play::attack_with;
    use crate::support::play::settle;
    use crate::support::{game::clear_summoning_sickness, inspect::tapped};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        flow::turn::AdditionalCombat,
    };
    let name = "Aurelia, the Warleader";
    let mut s = five_color_setup(&[name, "Gray Ogre", "Honest Work"]);
    let aurelia = s.force_permanent_on_battlefield(0, name);
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let original = card_of(&s, aurelia);
    clear_summoning_sickness(&mut s, other);
    let main = s.game().clone();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    let partial = s.game().clone();
    for viewer in 0..2 {
        let obs = Observation::for_player(s.game(), PlayerId(viewer));
        assert!(!obs
            .agent_permanents
            .iter()
            .chain(&obs.opponent_permanents)
            .any(|p| p.attacked_this_turn));
    }
    s.decline_attack();
    *s.game_mut() = partial;
    s.declare_attack();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(tapped(&s, other));
    settle(&mut s);
    assert!(!tapped(&s, other));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    let first = s.game().clone();
    for blink in [false, true] {
        *s.game_mut() = first.clone();
        let attacker = if blink {
            let away = move_card(&mut s, original, ZoneType::Exile);
            let back = move_card(&mut s, away, ZoneType::Battlefield);
            assert_eq!(s.game().state.turn.attack_count(back), 0);
            permanent_of(&s, back).unwrap()
        } else {
            aurelia
        };
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.current_step(), StepKind::BeginningOfCombat);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, attacker);
        assert_eq!(s.game().state.stack_objects.len(), usize::from(blink));
        assert_raid(&s, Some(0));
    }
    *s.game_mut() = main;
    clear_summoning_sickness(&mut s, aurelia);
    let aura = s.force_permanent_on_battlefield(1, "Honest Work");
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        original,
    ));
    assert!(s.game().characteristics(aurelia).abilities_lost);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, aurelia);
    assert!(s.game().state.stack_objects.is_empty());
    let aura_object = card_of(&s, aura);
    move_card(&mut s, aura_object, ZoneType::Graveyard);
    assert!(!s.game().characteristics(aurelia).abilities_lost);
    s.game_mut().state.permanents[aurelia]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, aurelia);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.turn.attack_count(original), 2);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().state.turn.attack_count(original), 0);
    assert_raid(&s, None);
}

#[test]
fn aurelia_that_entered_attacking_still_gets_a_first_declaration() {
    use crate::assert_raid;
    use crate::support::game::five_color_setup;
    use crate::support::inspect::card_of;
    use crate::support::inspect::library_card;
    use crate::support::play::attack_with;
    use managym::flow::turn::AdditionalCombat;
    use managym::flow::turn::StepKind;
    use managym::state::game_object::PlayerId;
    let name = "Aurelia, the Warleader";
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::clear_summoning_sickness(&mut s, ogre);
    let printed = s.game().state[library_card(&s, 0, name)].clone();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    let token = s
        .game_mut()
        .create_token_attacking(
            "token.soldier",
            PlayerId(0),
            managym::flow::combat::AttackTarget::Player(PlayerId(1)),
        )
        .unwrap();
    let object = card_of(&s, token);
    s.game_mut().state[object].become_copy_of(&printed, &[]);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.decline_attack();
    assert_raid(&s, None);
    assert_eq!(s.game().state.turn.attack_count(object), 0);
    assert!(s.game().state.stack_objects.is_empty());
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.game_mut().state.permanents[token]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, token);
    assert_eq!(s.game().state.turn.attack_count(object), 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn foundations_spell_angelic_edict() {
    use managym::state::zone::ZoneType;
    crate::check_targeted_removal("Angelic Edict", "Gray Ogre", "Sol Ring", ZoneType::Exile);
}

#[test]
fn foundations_spell_aetherize() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, zone_of};
    use crate::support::play::{attack_with, cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Aetherize", "Gray Ogre", "Hill Giant"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let stays = s.force_permanent_on_battlefield(0, "Hill Giant");
    let object = card_of(&s, attacker);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Aetherize");
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    assert_eq!(s.game().characteristics(stays).pt(), (3, 3));
}

#[test]
fn aetherize_returns_creatures_that_entered_attacking_until_combat_ends() {
    use crate::support::{
        game::{combat_priority_setup, force_new_card_in_hand},
        inspect::card_of,
        play::{cast_card, settle},
    };
    use managym::{
        flow::{combat::AttackTarget, turn::StepKind},
        state::{game_object::PlayerId, zone::ZoneType},
    };
    for step in [StepKind::EndOfCombat, StepKind::PostcombatMain] {
        let mut s = combat_priority_setup(&["Aetherize"]);
        let aetherize = force_new_card_in_hand(&mut s, 0, "Aetherize");
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        let token = s
            .game_mut()
            .create_token_attacking(
                "token.soldier",
                PlayerId(0),
                AttackTarget::Player(PlayerId(1)),
            )
            .unwrap();
        let object = card_of(&s, token);
        s.advance_to_active_step(0, step);
        s.set_player_mana_pool(0, "3U");
        cast_card(&mut s, aetherize);
        settle(&mut s);
        let moved_to_hand = s.game().state.events.iter().any(|event| matches!(
            event, managym::flow::event::GameEvent::CardMoved { departed: Some(id), to: ZoneType::Hand, .. }
            if *id == object
        ));
        assert_eq!(moved_to_hand, step == StepKind::EndOfCombat);
    }
}

#[test]
fn foundations_5e_boros_charm() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{keywords, mode_labels, offered_targets};
    use crate::support::play::{cast, choose_mode, settle};
    use managym::state::card::Keyword;
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["Boros Charm", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    let walker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::make_planeswalker(&mut s, walker);
    cast(&mut s, "Boros Charm");
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 3);
    let mut damage = s.clone();
    choose_mode(&mut damage, 0);
    let offers = offered_targets(&damage);
    assert!(offers.contains(&Target::Player(PlayerId(0))));
    assert!(offers.contains(&Target::Player(PlayerId(1))));
    assert!(offers.contains(&Target::Permanent(walker)));
    assert!(!offers.contains(&Target::Permanent(theirs)));
    assert!(!offers.contains(&Target::Permanent(ogre)));
    assert!(damage.choose_target(Target::Player(PlayerId(1))));
    settle(&mut damage);
    assert_eq!(damage.life(1), 16);
    let mut shield = s.clone();
    choose_mode(&mut shield, 1);
    settle(&mut shield);
    assert!(keywords(&shield, ogre).has(Keyword::Indestructible));
    assert!(!keywords(&shield, theirs).has(Keyword::Indestructible));
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(keywords(&s, theirs).has(Keyword::DoubleStrike));
    assert!(!keywords(&s, ogre).has(Keyword::DoubleStrike));
}

#[test]
fn boros_charm_saves_neither_zero_loyalty_nor_later_arrivals() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{card_of, counters_of, keywords, zone_of},
        play::{bolt, cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, permanent::CounterKind, zone::ZoneType};
    for loyalty in [3, 4] {
        let mut s = five_color_setup(&["Boros Charm", "Gray Ogre", "Lightning Bolt"]);
        let walker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        crate::make_planeswalker(&mut s, walker);
        let card = card_of(&s, walker);
        set_counters(&mut s, walker, CounterKind::Loyalty, loyalty);
        cast(&mut s, "Boros Charm");
        choose_mode(&mut s, 1);
        settle(&mut s);
        assert!(keywords(&s, walker).has(Keyword::Indestructible));
        let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
        assert!(!keywords(&s, late).has(Keyword::Indestructible));
        s.set_player_mana_pool(0, "R");
        bolt(&mut s, walker);
        if loyalty == 3 {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 1);
        }
    }
}

#[test]
fn prime_speaker_zegana_counts_greatest_other_power_then_draws_by_its_own() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, permanent_named},
        play::enter_and_settle,
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};
    for (other, count, draw) in [(None, 0, 1), (Some("Wilt-Leaf Liege"), 4, 6)] {
        let mut s = five_color_setup(&["Prime Speaker Zegana", "Wilt-Leaf Liege"]);
        if let Some(name) = other {
            s.force_permanent_on_battlefield(0, name);
        }
        let before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
        enter_and_settle(&mut s, "Prime Speaker Zegana");
        let prime = permanent_named(&s, "Prime Speaker Zegana");
        assert_eq!(counters(&s, prime), count);
        s.assert_zone_size(0, ZoneType::Hand, before + draw);
    }
}

#[test]
fn prime_speaker_zegana_ignores_simultaneous_entrants_and_draws_using_last_power() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, counters, hand, permanent_named},
        play::settle,
    };
    use managym::state::zone::ZoneType;
    let name = "Prime Speaker Zegana";
    let mut s = five_color_setup(&["Genesis Wave", name, "Craw Wurm", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::resolve_genesis_wave_into(&mut s, &[name, "Craw Wurm"], 6);
    let zegana = permanent_named(&s, name);
    assert_eq!(counters(&s, zegana), 2);
    assert_eq!(hand(&s, 0).len(), 3);
    let before = hand(&s, 0).len();
    let departed = card_of(&s, zegana);
    move_card(&mut s, departed, ZoneType::Exile);
    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, name);
    crate::support::play::stack_departures(&mut s);
    let new = permanent_named(&s, name);
    assert_eq!(counters(&s, new), 6);
    let ally = card_of(&s, ogre);
    move_card(&mut s, ally, ZoneType::Exile);
    let card = card_of(&s, new);
    assert_eq!(s.game().characteristics(new).power, 7);
    move_card(&mut s, card, ZoneType::Exile);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 7);
}

// Release notes: fdn/gates #2 (CR 305.6)
#[test]
fn gruul_guildgate_is_not_a_basic_land_type() {
    crate::support::play::tapped_dual_land_pays_either_color("Gruul Guildgate", "RG", |s, land| {
        let view = s.game().characteristics(land);
        assert_eq!(view.subtypes, ["Gate"]);
        assert!(!managym::state::subtype::is_basic_land_type("Gate"));
    });
}

#[test]
fn consuming_aberration_mills_even_when_its_spell_is_countered() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_top, plant_in_graveyard, response_priority_setup},
        inspect::zone_of,
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = response_priority_setup(&["Consuming Aberration", "Gray Ogre", "Counterspell"]);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(1, "2R");
    s.set_player_mana_pool(0, "UU");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Consuming Aberration");
    let revealed = pin_top(&mut s, &["Plains"])[0];
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    cast_card(&mut s, ogre);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    assert_eq!(zone_of(&s, revealed), Some(ZoneType::Library));

    let mut uncaught = s.clone();
    resolve_top(&mut uncaught);
    assert_eq!(zone_of(&uncaught, revealed), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&uncaught, ogre), Some(ZoneType::Stack));

    crate::counter_pending_spell(&mut s, ogre, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, revealed), Some(ZoneType::Graveyard));
}

const STAGE: &str = "Thespian's Stage";

fn stage_board(names: &[&str]) -> (Scenario, PermanentId) {
    let mut all = vec![STAGE];
    all.extend(names);
    let mut s = five_color_setup(&all);
    let stage = s.force_permanent_on_battlefield(0, STAGE);
    (s, stage)
}

fn stage_copy(s: &mut Scenario, stage: PermanentId, ability: usize, land: PermanentId) {
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(s, stage, ability);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(land)));
    }
    resolve_top(s);
}

fn land_name(s: &Scenario, id: PermanentId) -> String {
    s.game().characteristics(id).name.to_string()
}

/// Oracle ruling (2018-12-07): the Stage was already on the battlefield,
/// so "enters with" never applies: a Dark Depths copy has no ice counters.
#[test]
fn thespians_stage_copying_dark_depths_makes_marit_lage() {
    let (mut s, stage) = stage_board(&["Dark Depths"]);
    let depths = s.force_permanent_on_battlefield(1, "Dark Depths");
    set_counters(&mut s, depths, CounterKind::Ice, 10);
    stage_copy(&mut s, stage, 0, depths);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Marit Lage").len(), 1);
    assert_eq!(s.battlefield_permanents_named(1, "Dark Depths").len(), 1);
}

/// Oracle ruling (2018-12-07): no "when it enters" ability of the copied
/// land triggers, and becoming a copy doesn't untap the Stage.
#[test]
fn thespians_stage_copy_stays_tapped_without_entry_abilities() {
    let (mut s, stage) = stage_board(&["Bloodfell Caves"]);
    let caves = s.force_permanent_on_battlefield(1, "Bloodfell Caves");
    let life = s.life(0);
    stage_copy(&mut s, stage, 0, caves);
    settle(&mut s);
    assert_eq!(land_name(&s, stage), "Bloodfell Caves");
    assert!(tapped(&s, stage));
    assert_eq!(s.life(0), life);
}

/// Oracle ruling (2018-12-07): the copy has no duration, keeps this
/// ability, and a later copy overwrites it.
#[test]
fn thespians_stage_copy_keeps_the_ability_and_outlasts_the_turn() {
    let (mut s, stage) = stage_board(&["Bloodfell Caves"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let caves = s.force_permanent_on_battlefield(1, "Bloodfell Caves");
    stage_copy(&mut s, stage, 0, forest);
    assert_eq!(land_name(&s, stage), "Forest");
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.pass_priority();
    assert_eq!(land_name(&s, stage), "Forest");
    s.game_mut().state.permanents[stage]
        .as_mut()
        .unwrap()
        .tapped = false;
    stage_copy(&mut s, stage, 0, caves);
    assert_eq!(land_name(&s, stage), "Bloodfell Caves");
}

/// Oracle ruling (2018-12-07): counters and temporary effects aren't
/// copied, so an animated land is copied unanimated.
#[test]
fn thespians_stage_copies_an_animated_land_unanimated() {
    let (mut s, stage) = stage_board(&[]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    until_end_of_turn(&mut s, forest, Modification::BecomeCreature);
    set_counters(&mut s, forest, CounterKind::PlusOnePlusOne, 1);
    stage_copy(&mut s, stage, 0, forest);
    assert!(!s.game().characteristics(stage).types.is_creature());
    assert_eq!(counters_of(&s, stage, CounterKind::PlusOnePlusOne), 0);
}
