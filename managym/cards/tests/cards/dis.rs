//! Tests for cards filed in `src/dis.rs`, in card order.
use crate::support::game::{
    clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, move_to_hand,
};
use crate::support::inspect::offered_targets;
use crate::support::play::{attack_with, pass_until, settle};
use managym::agent::action::{ActionSpaceKind, ActionType};
use managym::flow::turn::StepKind;
use managym::state::game_object::Target;
use managym::state::zone::ZoneType;

/// Trygon Predator's combat damage trigger targets an artifact or enchantment
/// the damaged player controls, never its controller's own, and destroys it
/// only if its controller chooses to.
#[test]
fn trygon_predator_may_destroy_an_artifact_the_damaged_player_controls() {
    let mut s = five_color_setup(&["Trygon Predator", "Sol Ring"]);
    let trygon = s.force_permanent_on_battlefield(0, "Trygon Predator");
    let own = s.force_permanent_on_battlefield(0, "Sol Ring");
    let theirs = s.force_permanent_on_battlefield(1, "Sol Ring");
    clear_summoning_sickness(&mut s, trygon);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, trygon);
    s.advance_until(
        |s| !s.game().state.stack_objects.is_empty(),
        "Trygon's trigger".into(),
    );
    s.assert_life(1, 18);
    // The only legal target is chosen without a decision.
    assert!(!offered_targets(&s).contains(&Target::Permanent(own)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let pending = s.game().clone();
    for destroy in [false, true] {
        *s.game_mut() = pending.clone();
        assert!(s.take_action_by_type(if destroy {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        settle(&mut s);
        assert_eq!(s.game().state.permanents[theirs].is_none(), destroy);
        assert!(s.game().state.permanents[own].is_some());
    }
    assert_eq!(
        s.zone_size(1, ZoneType::Graveyard),
        1,
        "the destroyed Sol Ring"
    );

    // With no artifact or enchantment to target, the trigger leaves the
    // stack (CR 603.3d) and the game moves on.
    let mut s = five_color_setup(&["Trygon Predator", "Sol Ring"]);
    let trygon = s.force_permanent_on_battlefield(0, "Trygon Predator");
    let own = s.force_permanent_on_battlefield(0, "Sol Ring");
    clear_summoning_sickness(&mut s, trygon);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, trygon);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 18);
    assert!(s.game().state.permanents[own].is_some());
}

#[test]
fn foundations_5d_macabre_waltz() {
    use crate::support::game::{five_color_setup, move_from_library};
    use crate::support::inspect::{offered_cards, offered_targets, zone_of};
    use crate::support::play::{cast, choose, pass_until, select_card, settle, spend_colorless};
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Macabre Waltz", "Gray Ogre", "Hill Giant"]);
    let one = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    let two = move_from_library(&mut s, 0, "Hill Giant", ZoneType::Graveyard);
    let enemy = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    let empty = s.clone();
    let land = move_from_library(&mut s, 0, "Forest", ZoneType::Hand);
    cast(&mut s, "Macabre Waltz");
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(enemy)));
    for n in 0..=2 {
        let mut branch = s.clone();
        for id in [one, two].into_iter().take(n) {
            assert!(branch.choose_target(Target::GraveyardCard(id)));
        }
        if n < 2 {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        spend_colorless(&mut branch);
        pass_until(&mut branch, ActionSpaceKind::Discard);
        assert_eq!(branch.action_space().player, Some(PlayerId(0)));
        assert_eq!(offered_cards(&branch).len(), 1 + n);
        select_card(&mut branch, land);
        settle(&mut branch);
        for (i, id) in [one, two].into_iter().enumerate() {
            assert_eq!(
                zone_of(&branch, id),
                Some(if i < n {
                    ZoneType::Hand
                } else {
                    ZoneType::Graveyard
                })
            );
        }
        assert_eq!(zone_of(&branch, land), Some(ZoneType::Graveyard));
    }
    let mut s = empty;
    cast(&mut s, "Macabre Waltz");
    for id in [one, two] {
        assert!(s.choose_target(Target::GraveyardCard(id)));
    }
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(offered_cards(&s).len(), 2);
    select_card(&mut s, one);
    settle(&mut s);
    assert_eq!(zone_of(&s, one), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, two), Some(ZoneType::Hand));
}

#[test]
fn condemn_puts_an_equipped_attacker_in_its_owners_library_and_pays_its_controller() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library, move_to_hand, set_counters},
        inspect::{card_of, library, now, permanent, permanent_of, zone_of},
        play::{cast, cast_card, resolve_top},
    };
    use managym::state::{game_object::PlayerId, permanent::CounterKind};

    let mut s = five_color_unfunded_setup(&[
        "Condemn",
        "Hill Giant",
        "Bear Cub",
        "Insurrection",
        "Embercleave",
        "Unsummon",
    ]);
    let stolen = s.force_permanent_on_battlefield(1, "Hill Giant");
    let creature = card_of(&s, stolen);
    s.force_permanent_on_battlefield(0, "Bear Cub");
    let condemn = move_from_library(&mut s, 1, "Condemn", ZoneType::Hand);
    let unsummon = move_to_hand(&mut s, "Unsummon");
    s.set_player_mana_pool(0, "5RRR");
    cast(&mut s, "Insurrection");
    settle(&mut s);
    assert_eq!(permanent(&s, stolen).controller, PlayerId(0));
    set_counters(&mut s, stolen, CounterKind::PlusOnePlusOne, 1);

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, stolen);
    s.set_player_mana_pool(0, "3RR");
    let equipment = cast(&mut s, "Embercleave");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(stolen)));
    settle(&mut s);
    let equipment = permanent_of(&s, equipment).unwrap();
    assert_eq!(s.game().characteristics(stolen).pt(), (5, 5));

    s.set_player_mana_pool(1, "W");
    s.pass_priority();
    cast_card(&mut s, condemn);
    assert_eq!(offered_targets(&s), [Target::Permanent(stolen)]);
    assert!(s.choose_target(Target::Permanent(stolen)));

    let mut bounced = s.clone();
    bounced.set_player_mana_pool(0, "U");
    bounced.pass_priority(); // the caster holds priority until they pass (CR 117.3c)
    cast_card(&mut bounced, unsummon);
    assert!(bounced.choose_target(Target::Permanent(stolen)));
    settle(&mut bounced);
    assert_eq!(zone_of(&bounced, creature), Some(ZoneType::Hand));
    assert_eq!((bounced.life(0), bounced.life(1)), (20, 20));

    settle(&mut s);
    assert_eq!(library(&s, 1)[0], now(&s, creature));
    assert_eq!((s.life(0), s.life(1)), (25, 20));
    assert_eq!(permanent(&s, equipment).attached_object(), None);
}

#[test]
fn condemn_can_target_paradise_druid_as_soon_as_it_attacks() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::keywords,
        play::{cast_card, castable},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_unfunded_setup(&["Condemn", "Paradise Druid"]);
    let druid = s.force_permanent_on_battlefield(0, "Paradise Druid");
    let condemn = move_from_library(&mut s, 1, "Condemn", ZoneType::Hand);
    clear_summoning_sickness(&mut s, druid);
    s.set_player_mana_pool(1, "W");
    s.pass_priority();
    assert!(keywords(&s, druid).has(Keyword::Hexproof));
    assert!(!castable(&mut s, condemn));

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, druid);
    assert!(!keywords(&s, druid).has(Keyword::Hexproof));
    s.set_player_mana_pool(1, "W");
    s.pass_priority();
    cast_card(&mut s, condemn);
    assert_eq!(offered_targets(&s), [Target::Permanent(druid)]);
}

#[test]
fn cr_701_24d_loaming_shaman_shuffles_without_card_targets() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::{command, enter_until_target, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Loaming Shaman"]);
    let opponent = PlayerId(1);
    let ours = plant_in_graveyard(&mut s, 0, "Island");
    let theirs = plant_in_graveyard(&mut s, 1, "Plains");
    let library = |s: &crate::support::game::Scenario| {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, opponent)
            .to_vec()
    };
    let before = library(&s);
    enter_until_target(&mut s, "Loaming Shaman");
    assert!(s.choose_target(Target::Player(opponent)));
    let offers = s.action_space();
    assert!(offers.actions.iter().any(|action|
        matches!(action, Action::ChooseTarget { target: Target::GraveyardCard(card), .. } if *card == theirs)));
    assert!(offers.actions.iter().all(|action|
        !matches!(action, Action::ChooseTarget { target: Target::GraveyardCard(card), .. } if *card == ours)));

    let mut with_card = s.clone();
    assert!(with_card.choose_target(Target::GraveyardCard(theirs)));
    settle(&mut with_card);
    assert_eq!(library(&with_card).len(), before.len() + 1);
    assert_eq!(
        with_card
            .game()
            .state
            .zones
            .size(ZoneType::Graveyard, opponent),
        0
    );

    let (mut replay, _) = command(&mut s, |action| matches!(action, Action::Decline { .. }));
    for branch in [&mut s, &mut replay] {
        settle(branch);
        assert_eq!(library(branch).len(), before.len());
        assert_ne!(library(branch), before);
        assert!(branch
            .game()
            .state
            .zones
            .contains(theirs, ZoneType::Graveyard, opponent));
    }
}

/// Condemn targets only an attacking creature: a creature that is not
/// attacking leaves it uncastable until that creature attacks.
#[test]
fn condemn_has_no_target_without_an_attacking_creature() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        play::{cast_card, castable},
    };
    let mut s = five_color_unfunded_setup(&["Condemn", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let condemn = move_from_library(&mut s, 1, "Condemn", ZoneType::Hand);
    clear_summoning_sickness(&mut s, ogre);
    s.set_player_mana_pool(1, "W");
    s.pass_priority();
    assert!(!castable(&mut s, condemn));

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.set_player_mana_pool(1, "W");
    s.pass_priority();
    cast_card(&mut s, condemn);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
}

#[test]
fn loaming_shaman_shuffles_only_if_the_target_player_remains_legal() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{library, zone_of},
        play::{activate, enter_until_target, resolve_top, settle},
    };
    use managym::state::game_object::PlayerId;

    for lose_player in [false, true] {
        let mut s = five_color_setup(&["Loaming Shaman", "Crystal Barricade", "Scavenging Ooze"]);
        let card = plant_in_graveyard(&mut s, 1, "Forest");
        let response =
            (!lose_player).then(|| s.force_permanent_on_battlefield(0, "Scavenging Ooze"));
        enter_until_target(&mut s, "Loaming Shaman");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        assert!(s.choose_target(Target::GraveyardCard(card)));
        if let Some(response) = response {
            if s.action_space().player != Some(PlayerId(0)) {
                s.pass_priority();
            }
            activate(&mut s, response, 0);
            assert!(s.choose_target(Target::GraveyardCard(card)));
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        } else {
            s.force_permanent_on_battlefield(1, "Crystal Barricade");
        }
        let before = library(&s, 1);
        settle(&mut s);
        assert_eq!(library(&s, 1).len(), before.len());
        assert_eq!(library(&s, 1) == before, lose_player);
        if lose_player {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
    }
}

/// Graft 2: the Manipulator enters with two +1/+1 counters, and each other
/// creature entering lets it move one onto that creature, but only if its
/// controller chooses to and only while it has a counter to move.
#[test]
fn cytoplast_manipulator_grafts_counters_onto_entering_creatures() {
    use crate::support::{
        inspect::{counters, permanent_named},
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&[
        "Cytoplast Manipulator",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    cast(&mut s, "Cytoplast Manipulator");
    spend_colorless(&mut s);
    settle(&mut s);
    let manipulator = permanent_named(&s, "Cytoplast Manipulator");
    assert_eq!(counters(&s, manipulator), 2);
    // Declining moves nothing.
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(counters(&s, manipulator), 2);
    // Accepting moves one counter onto the entering creature.
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert_eq!(counters(&s, manipulator), 1);
    assert_eq!(counters(&s, permanent_named(&s, "Hill Giant")), 1);
    // Moving the last counter leaves a 0/0 Manipulator that dies.
    cast(&mut s, "Llanowar Elves");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert!(s.game().state.permanents[manipulator].is_none());
    assert_eq!(counters(&s, permanent_named(&s, "Llanowar Elves")), 1);
}

/// {U}, {T}: control of a creature with a +1/+1 counter lasts exactly as long
/// as the Manipulator stays on the battlefield, not as long as it stays untapped
/// or the counter stays on the target.
#[test]
fn cytoplast_manipulator_steals_only_while_it_remains() {
    use crate::support::{
        game::set_counters,
        inspect::permanent,
        play::{activate, bolt},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Cytoplast Manipulator",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let manipulator = s.force_permanent_on_battlefield(0, "Cytoplast Manipulator");
    set_counters(&mut s, manipulator, CounterKind::PlusOnePlusOne, 2);
    clear_summoning_sickness(&mut s, manipulator);
    let bare = s.force_permanent_on_battlefield(1, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 1);
    activate(&mut s, manipulator, 0);
    assert!(
        !offered_targets(&s).contains(&Target::Permanent(bare)),
        "a creature without a +1/+1 counter is not a legal target"
    );
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(permanent(&s, theirs).controller.0, 0);
    // Tapped Manipulator still keeps the creature; losing it returns it.
    bolt(&mut s, manipulator);
    settle(&mut s);
    assert!(s.game().state.permanents[manipulator].is_none());
    assert_eq!(permanent(&s, theirs).controller.0, 1);
}

/// Spell Snare's target is read from the spell's mana value on the stack, so an
/// X spell counts its announced X (CR 202.3e): Syncopate with X = 1 is mana
/// value 2 and a legal target, with X = 2 it is mana value 3 and is not.
#[test]
fn spell_snare_counts_announced_x_in_mana_value() {
    use crate::support::inspect::stack_spell_card;
    use crate::support::play::{cast, cast_card, castable, choose_mode};
    for (x, legal) in [(1, true), (2, false)] {
        let mut s = five_color_unfunded_setup(&["Spell Snare", "Syncopate", "Gray Ogre"]);
        s.set_player_mana_pool(0, "2R");
        let ogre = move_to_hand(&mut s, "Gray Ogre");
        cast_card(&mut s, ogre);
        let ogre = stack_spell_card(&s, "Gray Ogre");
        s.set_player_mana_pool(0, &format!("{x}U"));
        cast(&mut s, "Syncopate");
        choose_mode(&mut s, x);
        assert!(s.choose_target(Target::StackSpell(ogre)));
        s.set_player_mana_pool(0, "U");
        let snare = move_to_hand(&mut s, "Spell Snare");
        assert_eq!(castable(&mut s, snare), legal, "X = {x}");
    }
}

/// CR 614.1c: paying 2 life keeps it untapped; declining, or lacking the life,
/// leaves it tapped. Its land types supply both colors.
#[test]
fn shock_lands_enter_untapped_only_for_two_life() {
    for name in ["Breeding Pool"] {
        for (life, pay, tapped) in [(20, true, false), (20, false, true), (1, true, true)] {
            let mut s = crate::support::game::five_color_unfunded_setup(&[name]);
            s.game_mut().state.players[0].life = life;
            let id = crate::support::game::move_to_hand(&mut s, name);
            s.game_mut().scenario_refresh_priority().unwrap();
            crate::support::play::choose(
                &mut s,
                |a| matches!(a, managym::agent::action::Action::PlayLand { object, .. } if *object == id),
            );
            // At 1 life paying is not offered.
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::PayOrNot {
                crate::support::play::choose(&mut s, |a| {
                    (pay && life > 1) == matches!(a, managym::agent::action::Action::PayCost { .. })
                });
            }
            crate::support::play::settle(&mut s);
            let land = s.battlefield_permanents_named(0, name)[0];
            assert_eq!(
                s.game().state.permanents[land].as_ref().unwrap().tapped,
                tapped,
                "{name} {life} {pay}"
            );
            let paid = if tapped { 0 } else { 2 };
            assert_eq!(s.game().state.players[0].life, life - paid, "{name}");
        }
    }
}
