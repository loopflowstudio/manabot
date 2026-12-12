//! Tests for cards filed in `src/ulg.rs`, in card order.

use crate::support::inspect::{permanent_of, zone_of};
use crate::support::{
    game::{five_color_setup, Scenario},
    inspect::tapped,
    play::{activate, bolt, cast, cast_card, enter_and_settle, settle},
};
use managym::{
    agent::{action::ActionSpaceKind, observation::Observation},
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{PlayerId, Target},
        mana::Color,
        zone::ZoneType,
    },
};

/// No Mercy destroys any creature that deals damage to its controller,
/// regardless of who controls the source or whether the damage is combat damage.
#[test]
fn no_mercy_destroys_creatures_that_damage_you() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::card_of,
        play::{attack_with, resolve_everything},
    };
    let mut s = five_color_setup(&["No Mercy", "Hill Giant", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "No Mercy");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let giant_card = card_of(&s, giant);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.advance_to_active_step(1, StepKind::End);
    resolve_everything(&mut s);
    s.assert_life(0, 17);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));

    for controller in [0, 1] {
        let mut s = five_color_setup(&["No Mercy", "Goblin Sharpshooter"]);
        s.force_permanent_on_battlefield(0, "No Mercy");
        s.advance_to_active_step(controller, StepKind::Main);
        let shooter = s.force_permanent_on_battlefield(controller, "Goblin Sharpshooter");
        let shooter_card = card_of(&s, shooter);
        clear_summoning_sickness(&mut s, shooter);
        activate(&mut s, shooter, 0);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        settle(&mut s);
        s.assert_life(0, 19);
        assert_eq!(zone_of(&s, shooter_card), Some(ZoneType::Graveyard));
    }
}

/// A blocked attacker damages the blocker, not you: nothing is destroyed.
#[test]
fn no_mercy_ignores_damage_dealt_to_creatures() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{card_of, zone_of},
        play::{attack_with, resolve_everything},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["No Mercy", "Hill Giant", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "No Mercy");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let giant_card = card_of(&s, giant);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    crate::support::play::pass_until(
        &mut s,
        managym::agent::action::ActionSpaceKind::DeclareBlocker,
    );
    s.declare_block();
    s.advance_to_active_step(1, StepKind::End);
    resolve_everything(&mut s);
    s.assert_life(0, 20);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Battlefield));
}

#[test]
fn rancor_grants_trample_and_returns_only_from_the_battlefield() {
    let mut s = five_color_setup(&["Rancor", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let rancor = cast(&mut s, "Rancor");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let creature = s.game().characteristics(ogre);
    assert_eq!(creature.pt(), (4, 2));
    assert!(creature.keywords.has(Keyword::Trample));
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, rancor), Some(ZoneType::Hand));

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_card(&mut s, rancor);
    assert!(s.choose_target(Target::Permanent(ogre)));
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, rancor), Some(ZoneType::Graveyard));
}

#[test]
fn treetop_village_enters_tapped_and_becomes_a_3_3_green_ape_until_end_of_turn() {
    let mut s = five_color_setup(&["Treetop Village"]);
    let object = enter_and_settle(&mut s, "Treetop Village");
    let village = permanent_of(&s, object).unwrap();
    assert!(tapped(&s, village));
    activate(&mut s, village, 0);
    settle(&mut s);
    let view = s.game().characteristics(village);
    assert!(view.is_creature() && view.is_land());
    assert_eq!((view.power, view.toughness), (3, 3));
    assert!(view.creature_types.contains("Ape"));
    assert!(view.keywords.has(Keyword::Trample));
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        vec![Color::Green]
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s.game().characteristics(village).is_creature());
}

/// CR 302.6: a land animated on the turn it came under its controller's
/// control cannot attack; one controlled since the turn began can. The
/// observation reports sickness only while it is a creature without haste.
#[test]
fn treetop_village_animated_the_turn_it_enters_cannot_attack() {
    let mut s = five_color_setup(&["Treetop Village"]);
    s.allow_priority_floats();
    let object = enter_and_settle(&mut s, "Treetop Village");
    let village = permanent_of(&s, object).unwrap();
    s.game_mut().state.permanents[village]
        .as_mut()
        .unwrap()
        .tapped = false;
    let id = s.game().state.permanents[village].as_ref().unwrap().id.0 as i32;
    let sick = |s: &Scenario| {
        Observation::for_player(s.game(), PlayerId(0))
            .agent_permanents
            .iter()
            .find(|row| row.id == id)
            .map(|row| row.is_summoning_sick)
    };
    let can_tap = |s: &mut Scenario| {
        use managym::agent::action::Action;
        s.game_mut().scenario_refresh_priority().unwrap();
        s.action_space().actions.iter().any(|action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == village))
    };
    assert_eq!(sick(&s), Some(false), "a land is never sick");
    assert!(can_tap(&mut s));
    activate(&mut s, village, 0);
    settle(&mut s);
    assert_eq!(sick(&s), Some(true), "an Ape that entered this turn");
    assert!(!can_tap(&mut s));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_ne!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1G");
    activate(&mut s, village, 0);
    settle(&mut s);
    assert!(can_tap(&mut s));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
}

#[test]
fn treetop_village_reanimation_overwrites_base_size_but_keeps_modifiers() {
    use crate::support::game::{set_counters, until_end_of_turn};
    use managym::state::{effect::Modification, permanent::CounterKind};
    let mut s = five_color_setup(&["Treetop Village"]);
    let village = s.force_permanent_on_battlefield(0, "Treetop Village");
    activate(&mut s, village, 0);
    settle(&mut s);
    until_end_of_turn(
        &mut s,
        village,
        Modification::SetBasePt {
            power: Some(5),
            toughness: Some(5),
        },
    );
    set_counters(&mut s, village, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(village).pt(), (6, 6));
    activate(&mut s, village, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(village).pt(), (4, 4));
}

#[test]
fn crop_rotation_sacrifices_a_land_to_fetch_any_land() {
    use crate::support::play::{cast_owned, settle, spend_colorless};
    use managym::state::zone::ZoneType;
    let mut s = crate::support::game::five_color_setup(&["Crop Rotation", "Forest"]);
    s.force_permanent_on_battlefield(0, "Forest");
    cast_owned(&mut s, "Crop Rotation");
    spend_colorless(&mut s);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        s.step_action(0);
    }
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), 0);
    while s.action_space().kind == ActionSpaceKind::Priority {
        s.pass_priority();
    }
    let library = s.zone_size(0, ZoneType::Library);
    s.step_action(0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), 1);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 1);
}

/// Defense of the Heart: at your upkeep, if an opponent controls three or more
/// creatures, sacrifice it and fetch up to two creatures onto the battlefield.
#[test]
fn defense_of_the_heart_fetches_two_creatures_when_the_opponent_has_three() {
    let mut s = five_color_setup(&["Defense of the Heart", "Gray Ogre", "Hill Giant"]);
    let heart = s.force_permanent_on_battlefield(0, "Defense of the Heart");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    let mut picked = 0;
    for _ in 0..30 {
        let offered = crate::support::inspect::offered_cards(&s);
        if picked < 2 && !offered.is_empty() {
            crate::support::play::select_card(&mut s, offered[0]);
            picked += 1;
        } else if picked > 0 && s.action_space().kind != ActionSpaceKind::Priority {
            crate::support::play::choose(&mut s, |a| {
                matches!(a, managym::agent::action::Action::Decline { .. })
            });
        } else if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.permanents[heart].is_none()
        {
            break;
        } else {
            s.step_action(0);
        }
    }
    assert!(s.game().state.permanents[heart].is_none(), "sacrificed");
    let fetched = s.battlefield_permanents_named(0, "Gray Ogre").len()
        + s.battlefield_permanents_named(0, "Hill Giant").len();
    assert_eq!(fetched, 2);
}

/// Defense of the Heart ruling: the trigger rechecks "an opponent controls three
/// or more creatures" as it resolves, and does nothing if that no longer holds.
#[test]
fn defense_of_the_heart_trigger_does_nothing_if_the_opponent_drops_below_three() {
    let mut s = five_color_setup(&["Defense of the Heart", "Gray Ogre", "Hill Giant"]);
    let heart = s.force_permanent_on_battlefield(0, "Defense of the Heart");
    let ogres: Vec<_> = (0..3)
        .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
        .collect();
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !s.game().state.stack_objects.is_empty() || !s.game().state.pending_triggers.is_empty(),
        "the trigger fires with three opposing creatures"
    );
    let ogre_card = crate::support::inspect::card_of(&s, ogres[0]);
    crate::support::game::move_card(&mut s, ogre_card, ZoneType::Graveyard);
    for _ in 0..10 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
        if s.current_step() != StepKind::Upkeep {
            break;
        }
    }
    assert!(
        s.game().state.permanents[heart].is_some(),
        "the intervening if fails on resolution, so it is not sacrificed"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant").len(), 0);
}

/// Defense of the Heart ruling: once triggered, the ability resolves even if the
/// enchantment has already left the battlefield.
#[test]
fn defense_of_the_heart_trigger_resolves_after_the_enchantment_leaves() {
    let mut s = five_color_setup(&["Defense of the Heart", "Gray Ogre", "Hill Giant"]);
    let heart = s.force_permanent_on_battlefield(0, "Defense of the Heart");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.game_mut().scenario_refresh_priority().unwrap();
    let heart_card = crate::support::inspect::card_of(&s, heart);
    crate::support::game::move_card(&mut s, heart_card, ZoneType::Graveyard);
    let mut picked = 0;
    for _ in 0..30 {
        let offered = crate::support::inspect::offered_cards(&s);
        if picked < 2 && !offered.is_empty() {
            crate::support::play::select_card(&mut s, offered[0]);
            picked += 1;
        } else if picked > 0 && s.action_space().kind != ActionSpaceKind::Priority {
            crate::support::play::choose(&mut s, |a| {
                matches!(a, managym::agent::action::Action::Decline { .. })
            });
        } else if picked > 0 {
            break;
        } else {
            s.step_action(0);
        }
    }
    let fetched = s.battlefield_permanents_named(0, "Gray Ogre").len()
        + s.battlefield_permanents_named(0, "Hill Giant").len();
    assert_eq!(fetched, 2, "the trigger still fetches two creatures");
}
