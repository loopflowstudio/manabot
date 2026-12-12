//! Darksteel.
use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, move_to_hand, pin_top, until_end_of_turn},
    inspect::{card_of, now, zone_of},
    play::{activate, cast, select_card, settle},
};
use managym::{
    flow::event::GameEvent,
    state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::PlayerId,
        zone::ZoneType,
    },
};

#[test]
fn milling_colossus_reveals_and_shuffles_without_a_zone_change() {
    let mut s = five_color_setup(&["Darksteel Colossus", "Dryad Militant", "Sparring Dummy"]);
    s.force_permanent_on_battlefield(1, "Dryad Militant");
    let dummy = s.force_permanent_on_battlefield(0, "Sparring Dummy");
    clear_summoning_sickness(&mut s, dummy);
    let colossus = pin_top(&mut s, &["Darksteel Colossus"])[0];
    let definition = s.game().state[colossus].definition_id;
    let known = &mut s.game_mut().state.players[0].known_library;
    known.own.insert(0, definition);
    known.public.insert(0, definition);
    let count = s.zone_size(0, ZoneType::Library);
    activate(&mut s, dummy, 0);
    let mut fork = s.clone();
    for game in [&mut s, &mut fork] {
        let cursor = game.game().state.events.len();
        settle(game);
        assert_eq!(zone_of(game, colossus), Some(ZoneType::Library));
        assert_ne!(now(game, colossus), colossus);
        assert!(game.game().state.live(colossus).is_none());
        assert_eq!(game.zone_size(0, ZoneType::Library), count);
        assert!(game.game().state.players[0].known_library.is_empty());
        let events: Vec<_> = game.game().state.events.iter().skip(cursor).collect();
        assert_eq!(events.iter().filter(|e| matches!(e, GameEvent::CardRevealed { owner: PlayerId(0), definition: d } if *d == definition)).count(), 1);
        assert!(!events.iter().any(
            |e| matches!(e, GameEvent::CardMoved { departed: Some(o), .. } if *o == colossus)
        ));
    }
    assert_eq!(
        s.game().state.deterministic_hash(),
        fork.game().state.deterministic_hash()
    );
}

#[test]
fn discarding_colossus_reveals_the_card_and_returns_it_to_its_library() {
    let mut s = five_color_setup(&["Darksteel Colossus", "Seize the Spoils"]);
    s.set_player_mana_pool(0, "2R");
    let card = move_to_hand(&mut s, "Darksteel Colossus");
    let definition = s.game().state[card].definition_id;
    cast(&mut s, "Seize the Spoils");
    select_card(&mut s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
    assert_ne!(now(&s, card), card);
    assert!(s
        .game()
        .state
        .events
        .iter()
        .any(|e| matches!(e, GameEvent::CardRevealed { definition: d, .. } if *d == definition)));
}

#[test]
fn losing_indestructible_allows_destruction_and_losing_all_abilities_allows_death() {
    let mut s = five_color_setup(&["Darksteel Colossus", "Fumigate"]);
    let id = s.force_permanent_on_battlefield(1, "Darksteel Colossus");
    let card = card_of(&s, id);
    for (loss, zone) in [
        (None, ZoneType::Battlefield),
        (
            Some(Modification::LoseKeywords(Keywords::of(&[
                Keyword::Indestructible,
            ]))),
            ZoneType::Library,
        ),
        (Some(Modification::LoseAllAbilities), ZoneType::Graveyard),
    ] {
        let mut branch = s.clone();
        if let Some(loss) = loss {
            until_end_of_turn(&mut branch, id, loss);
        }
        cast(&mut branch, "Fumigate");
        settle(&mut branch);
        assert_eq!(zone_of(&branch, card), Some(zone));
    }
}

#[test]
fn colossus_survives_damage_but_shuffles_after_sacrifice_or_zero_toughness() {
    use crate::support::{
        inspect::permanent,
        play::{attack_with, bolt},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = five_color_setup(&[
        "Darksteel Colossus",
        "Treetop Snarespinner",
        "Lightning Bolt",
        "Blasphemous Edict",
        "Fumigate",
    ]);
    let colossus = s.force_permanent_on_battlefield(1, "Darksteel Colossus");
    let card = card_of(&s, colossus);
    let spinner = s.force_permanent_on_battlefield(0, "Treetop Snarespinner");
    clear_summoning_sickness(&mut s, spinner);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, spinner);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, colossus).damage, 1);
    let mut destroy = s.clone();
    destroy.set_player_mana_pool(0, "3WW");
    cast(&mut destroy, "Fumigate");
    settle(&mut destroy);
    assert_eq!(zone_of(&destroy, card), Some(ZoneType::Battlefield));

    let mut damage = s.clone();
    until_end_of_turn(
        &mut damage,
        colossus,
        Modification::ModifyPt {
            power: 0.into(),
            toughness: (-7).into(),
        },
    );
    damage.set_player_mana_pool(0, "R");
    bolt(&mut damage, colossus);
    assert_eq!(permanent(&damage, colossus).damage, 4);
    assert_eq!(zone_of(&damage, card), Some(ZoneType::Battlefield));

    until_end_of_turn(
        &mut damage,
        colossus,
        Modification::ModifyPt {
            power: 0.into(),
            toughness: (-4).into(),
        },
    );
    damage.pass_priority();
    assert_eq!(zone_of(&damage, card), Some(ZoneType::Library));
    s.set_player_mana_pool(0, "3BB");
    cast(&mut s, "Blasphemous Edict");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
}

/// Modular 1 counts +1/+1 counters as the Ravager last existed (CR 704.8,
/// 603.10a), /// and its sacrifice ability feeds the counter back onto itself.
#[test]
fn arcbound_ravager_grows_by_sacrifice_and_passes_its_counters_on_dying() {
    use crate::support::{
        game::set_counters,
        inspect::{card_of, counters, counters_of},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{permanent::CounterKind, target::Target},
    };
    let mut s = five_color_setup(&["Arcbound Ravager", "Darksteel Colossus", "Lightning Bolt"]);
    let ravager = s.force_permanent_on_battlefield(0, "Arcbound Ravager");
    let colossus = s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    // Printed 0/0: it is a creature only through its entry counter.
    set_counters(&mut s, ravager, CounterKind::PlusOnePlusOne, 1);
    // Sacrificing the Colossus (it shuffles into the library) feeds the Ravager.
    let colossus_card = card_of(&s, colossus);
    activate(&mut s, ravager, 0);
    select_card(&mut s, colossus_card);
    settle(&mut s);
    assert_eq!(counters(&s, ravager), 2);
    let colossus = s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    // A 2/2 dies to Bolt; its two +1/+1 counters were on it as it died.
    crate::support::play::bolt(&mut s, ravager);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.game().state.permanents[ravager].is_none());
    assert!(s.choose_target(Target::Permanent(colossus)));
    // "You may" is chosen as the ability resolves.
    crate::support::play::resolve_top(&mut s);
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, colossus, CounterKind::PlusOnePlusOne), 2);
}

/// 2020-08-07 ruling: it can target itself once animated.
#[test]
fn blinkmoth_nexus_flies_and_pumps_itself() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{activate, animate_land, settle},
    };
    use managym::state::{card::Keyword, target::Target};

    let mut s = five_color_setup(&["Blinkmoth Nexus"]);
    let nexus = s.force_permanent_on_battlefield(0, "Blinkmoth Nexus");
    clear_summoning_sickness(&mut s, nexus);
    animate_land(&mut s, nexus, 0, "1");
    let view = s.game().characteristics(nexus);
    assert!(view.is_creature() && view.is_land() && view.types.is_artifact());
    assert!(view.has_subtype("Blinkmoth") && view.keywords.has(Keyword::Flying));
    assert_eq!(view.pt(), (1, 1));
    drop(view);
    s.set_player_mana_pool(0, "1");
    activate(&mut s, nexus, 1);
    assert!(s.choose_target(Target::Permanent(nexus)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(nexus).pt(), (2, 2));
}

/// 2020-08-07 ruling: animating it again after it blocked leaves it blocking.
#[test]
fn blinkmoth_nexus_activated_after_blocking_stays_in_combat() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{choose, pass_until, resolve_top},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
    };

    let mut s = five_color_setup(&["Blinkmoth Nexus", "Gray Ogre"]);
    let nexus = s.force_permanent_on_battlefield(0, "Blinkmoth Nexus");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    clear_summoning_sickness(&mut s, ogre);
    crate::support::play::attack_with(&mut s, ogre);
    // The defender holds priority second, so `activate`'s refresh won't do.
    let animate = |s: &mut crate::support::game::Scenario| {
        s.set_player_mana_pool(0, "1");
        s.pass_priority();
        choose(s, |a| {
            matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. }
                if *permanent == nexus)
        });
        resolve_top(s);
    };
    animate(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    animate(&mut s);
    s.advance_to_step(StepKind::PostcombatMain);
    assert!(s.game().state.permanents[nexus].is_none(), "dealt damage");
    s.assert_life(0, 20);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 1);
}

#[test]
fn blinkmoth_nexus_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Blinkmoth Nexus", 0, "1");
}

/// Sword of Fire and Ice: +2/+2, and a connecting equipped creature has the
/// Sword deal 2 damage to any target and its controller draw a card.
#[test]
fn sword_of_fire_and_ice_pings_and_draws_when_the_equipped_creature_connects() {
    use crate::support::play::{attack_with, pass_until};
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::Target,
    };

    let mut s = five_color_setup(&["Sword of Fire and Ice", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let sword = s.force_permanent_on_battlefield(0, "Sword of Fire and Ice");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    let hand_before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 14);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);
}

/// Protection from red and from blue: neither a red nor a blue spell can
/// target the equipped creature (CR 702.16b).
#[test]
fn sword_of_fire_and_ice_grants_protection_from_red_and_blue() {
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Sword of Fire and Ice",
        "Gray Ogre",
        "Lightning Bolt",
        "Unsummon",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sword = s.force_permanent_on_battlefield(0, "Sword of Fire and Ice");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    crate::support::play::cast_card(&mut s, bolt);
    assert!(
        !s.choose_target(Target::Permanent(ogre)),
        "a red spell cannot target it"
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    // Unsummon's only creature is the protected one, so it has no legal target.
    s.set_player_mana_pool(0, "U");
    let unsummon = move_to_hand(&mut s, "Unsummon");
    assert!(!crate::support::inspect::can_cast(&s, unsummon));
}

/// A trigger target that became illegal (hexproof) before resolution means the
/// ability does not resolve: no damage and no card drawn (CR 608.2b).
#[test]
fn sword_of_fire_and_ice_draws_nothing_when_its_target_became_illegal() {
    use crate::support::play::{attack_with, pass_until};
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::Target,
    };

    let mut s = five_color_setup(&["Sword of Fire and Ice", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .tapped = true;
    let sword = s.force_permanent_on_battlefield(0, "Sword of Fire and Ice");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let hand_before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    until_end_of_turn(
        &mut s,
        giant,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before, "no card drawn");
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 0);
}
