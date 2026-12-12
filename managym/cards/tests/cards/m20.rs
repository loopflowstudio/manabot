//! Tests for cards filed in `src/m20.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::{now, permanent_of, zone_of};
use crate::support::{
    game::five_color_setup,
    play::{cast, settle, spend_colorless},
};
use managym::{
    agent::action::Action,
    state::{game_object::Target, zone::ZoneType},
};

#[test]
fn spectral_sailor_draw_ability_survives_the_sources_destruction() {
    let mut s = five_color_setup(&["Spectral Sailor", "Lightning Strike"]);
    let sailor = s.force_permanent_on_battlefield(0, "Spectral Sailor");
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a,Action::ActivateAbility{permanent,..} if *permanent==sailor))
        .unwrap();
    s.step_action(index);
    spend_colorless(&mut s);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(sailor)));
    settle(&mut s);
    assert!(s.game().state.permanents[sailor].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

#[test]
fn agent_of_treachery_steals_and_draws_three_with_three_unowned_permanents() {
    use crate::support::{inspect::permanent, play::resolve_everything};
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Agent of Treachery", "Gray Ogre"]);
    s.set_player_mana_pool(0, "30UUUUUUUU");
    let ogres: Vec<_> = (0..3)
        .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
        .collect();
    for (stolen, ogre) in ogres.iter().enumerate() {
        cast(&mut s, "Agent of Treachery");
        spend_colorless(&mut s);
        settle_until_target(&mut s, Target::Permanent(*ogre));
        assert_eq!(permanent(&s, *ogre).controller, PlayerId(0));
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            stolen + 1
        );
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_step(StepKind::End);
    resolve_everything(&mut s);
    // Each of the three Agents triggers.
    s.assert_zone_size(0, ZoneType::Hand, hand + 9);
}

#[test]
fn agent_of_treachery_draws_nothing_with_two_unowned_permanents() {
    use crate::support::play::resolve_everything;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Agent of Treachery", "Gray Ogre"]);
    s.set_player_mana_pool(0, "30UUUUUUUU");
    for _ in 0..2 {
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Agent of Treachery");
        spend_colorless(&mut s);
        settle_until_target(&mut s, Target::Permanent(ogre));
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_step(StepKind::End);
    resolve_everything(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand);
}

#[test]
fn agent_of_treachery_counts_a_temporary_theft_then_rechecks_on_resolution() {
    use crate::support::{
        inspect::{card_of, permanent},
        play::{cast_owned, resolve_top},
    };
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};

    let mut s = five_color_setup(&["Agent of Treachery", "Gray Ogre", "Insurrection"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    let enemies = [(); 3].map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"));
    let agent = cast(&mut s, "Agent of Treachery");
    settle_until_target(&mut s, Target::Permanent(enemies[0]));
    cast_owned(&mut s, "Insurrection");
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let before = s.zone_size(0, ZoneType::Hand);
    let mut loses_one = s.clone();
    let ogre = card_of(&loses_one, enemies[2]);
    move_card(&mut loses_one, ogre, ZoneType::Graveyard);
    resolve_top(&mut loses_one);
    loses_one.assert_zone_size(0, ZoneType::Hand, before);

    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, before + 3);
    move_card(&mut s, agent, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, enemies[0]).controller, PlayerId(0));
    for enemy in &enemies[1..] {
        assert_eq!(permanent(&s, *enemy).controller, PlayerId(1));
    }
}

/// Resolve the cast creature, aiming its entry trigger at `target`.
fn settle_until_target(s: &mut crate::support::game::Scenario, target: Target) {
    for _ in 0..20 {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(target));
        } else if s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.pending_triggers.is_empty()
        {
            return;
        } else {
            s.pass_priority();
        }
    }
    panic!("entry trigger did not settle");
}

#[test]
fn brought_back_returns_only_cards_put_into_the_graveyard_from_the_battlefield_this_turn() {
    use crate::support::{
        game::{move_from_library, set_counters},
        inspect::{card_of, offered_targets, permanent},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Brought Back", "Gray Ogre", "Lightning Strike"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let died = card_of(&s, ogre);
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let left = card_of(&s, other);
    let milled = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    // The second Ogre leaves the battlefield and comes back to its owner's
    // graveyard by another route: graveyard to exile to graveyard is a new
    // object, so it no longer qualifies.
    let left = move_card(&mut s, left, ZoneType::Graveyard);
    let left = move_card(&mut s, left, ZoneType::Exile);
    let left = move_card(&mut s, left, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Brought Back");
    let offered = offered_targets(&s);
    let graveyard = |object| {
        s.game()
            .state
            .live(now(&s, object))
            .map(Target::GraveyardCard)
    };
    assert!(offered.contains(&graveyard(died).unwrap()));
    assert!(!offered.contains(&graveyard(milled).unwrap()));
    assert!(!offered.contains(&graveyard(left).unwrap()));
    assert!(s.choose_target(graveyard(died).unwrap()));
    settle(&mut s);
    let returned = permanent_of(&s, died).expect("returned");
    assert!(permanent(&s, returned).tapped);
    // A new object: no counters and no damage carried over.
    assert_eq!(permanent(&s, returned).counters.iter().count(), 0);
    for object in [milled, left] {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    }
}

/// Brineborn Cutthroat has flash and grows only from spells its controller
/// casts during an opponent's turn.
#[test]
fn brineborn_cutthroat_grows_only_from_spells_cast_on_an_opponents_turn() {
    use crate::support::{
        game::{force_new_card_in_hand, Scenario},
        inspect::counters_of,
        play::{cast_card, castable},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind, player::ManaPayment},
    };
    let bolt = |s: &mut Scenario| {
        let card = force_new_card_in_hand(s, 0, "Lightning Bolt");
        cast_card(s, card);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(s);
    };
    let mut s = five_color_setup(&["Brineborn Cutthroat", "Lightning Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let flashed = force_new_card_in_hand(&mut s, 0, "Brineborn Cutthroat");
    cast_card(&mut s, ogre);
    assert!(castable(&mut s, flashed), "flash");
    settle(&mut s);
    let cutthroat = s.force_permanent_on_battlefield(0, "Brineborn Cutthroat");
    bolt(&mut s);
    assert_eq!(counters_of(&s, cutthroat, CounterKind::PlusOnePlusOne), 0);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    s.pass_priority();
    bolt(&mut s);
    assert_eq!(counters_of(&s, cutthroat, CounterKind::PlusOnePlusOne), 1);
    s.assert_life(1, 14);
}

/// Gnarlback Rhino draws when its controller casts a spell targeting it;
/// not for a spell aimed elsewhere, nor for an opponent's spell targeting it.
#[test]
fn brineborn_cutthroat_cannot_see_its_own_cast_and_grows_if_the_next_is_countered() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters, permanent_of, zone_of},
        play::{cast_card, resolve_top},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Brineborn Cutthroat", "Lightning Bolt", "Counterspell"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "1U");
    let cutthroat = force_new_card_in_hand(&mut s, 0, "Brineborn Cutthroat");
    cast_card(&mut s, cutthroat);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    let cutthroat = permanent_of(&s, cutthroat).unwrap();
    assert_eq!(counters(&s, cutthroat), 0);

    s.pass_priority(); // active player 1 gives player 0 a new priority.
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let mut countered = s.clone();
    countered.set_player_mana_pool(1, "UU");
    crate::counter_pending_spell(&mut countered, bolt, 1);
    resolve_top(&mut countered);
    assert_eq!(counters(&countered, cutthroat), 1);
    countered.assert_life(1, 20);

    resolve_top(&mut s);
    assert_eq!(counters(&s, cutthroat), 1);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Stack));
}

#[test]
fn gnarlback_rhino_draws_when_you_cast_a_spell_targeting_it() {
    use crate::support::{game::force_new_card_in_hand, inspect::hand, play::cast_card};
    use managym::state::{game_object::PlayerId, player::ManaPayment};
    let mut s = five_color_setup(&[
        "Gnarlback Rhino",
        "Lightning Bolt",
        "Gray Ogre",
        "Fancy Footwork",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let rhino = s.force_permanent_on_battlefield(0, "Gnarlback Rhino");
    let bolt_at = |s: &mut crate::support::game::Scenario, player: usize, target: Target| {
        let card = force_new_card_in_hand(s, player, "Lightning Bolt");
        cast_card(s, card);
        assert!(s.choose_target(target));
        settle(s);
    };
    bolt_at(&mut s, 0, Target::Player(PlayerId(1)));
    assert!(hand(&s, 0).is_empty());
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let footwork = force_new_card_in_hand(&mut s, 0, "Fancy Footwork");
    cast_card(&mut s, footwork);
    assert!(s.choose_target(Target::Permanent(other)));
    assert!(s.choose_target(Target::Permanent(rhino)));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    s.pass_priority();
    bolt_at(&mut s, 1, Target::Permanent(rhino));
    assert_eq!(hand(&s, 0).len(), 1);
    assert!(hand(&s, 1).is_empty());
}

/// Cryptic Caves' draw ability is offered only while its controller
/// controls five or more lands, Caves included, and sacrifices it.
#[test]
fn gnarlback_rhino_triggers_once_even_when_a_spell_targets_it_twice() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, zone_of},
        play::{cast_card, choose, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Gnarlback Rhino", "Sublime Epiphany", "Counterspell"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(1, "UU");
    let rhino = s.force_permanent_on_battlefield(0, "Gnarlback Rhino");
    let spell = force_new_card_in_hand(&mut s, 0, "Sublime Epiphany");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 2); // Return a nonland permanent.
    choose_mode(&mut s, 3); // Copy a creature you control.
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(rhino)));
    assert!(s.choose_target(Target::Permanent(rhino)));
    let before = hand(&s, 0).len();
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let mut countered = s.clone();
    crate::counter_pending_spell(&mut countered, spell, 1);
    resolve_top(&mut countered);
    assert_eq!(hand(&countered, 0).len(), before + 1);

    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
}

#[test]
fn cryptic_caves_draws_only_with_five_lands() {
    use crate::support::{
        game::{five_color_setup, force_lands},
        inspect::hand,
        play::{activate, offers_ability, settle},
    };
    let mut s = five_color_setup(&["Cryptic Caves"]);
    let caves = s.force_permanent_on_battlefield(0, "Cryptic Caves");
    let lands = s.zone_size(0, managym::state::zone::ZoneType::Battlefield);
    force_lands(&mut s, 0, "Island", 4usize.saturating_sub(lands));
    force_lands(&mut s, 1, "Island", 5);
    s.set_player_mana_pool(0, "1");
    assert!(!offers_ability(&mut s, caves, 0), "four lands");
    let second = s.force_permanent_on_battlefield(0, "Cryptic Caves");
    s.set_player_mana_pool(0, "2");
    assert!(offers_ability(&mut s, caves, 0), "five lands");
    let before = hand(&s, 0).len();
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    activate(&mut s, caves, 0);
    assert!(s.game().state.permanents[caves].is_none(), "sacrificed");
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    assert!(
        !offers_ability(&mut s, second, 0),
        "four lands after the cost"
    );
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
}

#[test]
fn token_producer_rapacious_dragon() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Rapacious Dragon"]);
    enter_and_settle(&mut s, "Rapacious Dragon");
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
}

#[test]
fn foundations_grant_empyrean_eagle() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::card_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Empyrean Eagle", "Wind Drake", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Wind Drake");
    let enemy = s.force_permanent_on_battlefield(1, "Wind Drake");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(ally).pt();
    let source = s.force_permanent_on_battlefield(0, "Empyrean Eagle");
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (base.0 + 1, base.1 + 1)
    );
    assert_eq!(s.game().characteristics(source).power, 2);
    assert_eq!(s.game().characteristics(other).pt(), (2, 2));
    assert_eq!(s.game().characteristics(enemy).pt(), base);
    s.game_mut().state.permanents[ally].as_mut().unwrap().damage = base.1;
    s.pass_priority();
    assert!(s.game().state.permanents[ally].is_some());
    let card = card_of(&s, source);
    let ally_card = card_of(&s, ally);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(ally).pt(), base);
    s.pass_priority();
    assert_eq!(
        crate::support::inspect::zone_of(&s, ally_card),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn foundations_5e_devout_decree() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, offered_targets, zone_of};
    use crate::support::play::{cast, pass_until, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Devout Decree",
        "Typhoid Rats",
        "Gray Ogre",
        "Savannah Lions",
    ]);
    let rats = s.force_permanent_on_battlefield(1, "Typhoid Rats");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    let card = card_of(&s, rats);
    cast(&mut s, "Devout Decree");
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(rats)));
    assert!(offers.contains(&Target::Permanent(ogre)));
    assert!(!offers.contains(&Target::Permanent(lions)));
    assert!(s.choose_target(Target::Permanent(rats)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    settle(&mut s);
}

/// "{T}: Another target creature with power 2 or less can't be blocked this
/// turn": it offers every other creature with power 2 or less, whoever
/// controls it, and the chosen Ogre is not asked to be blocked.
#[test]
fn foundations_5f_goblin_smuggler() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::offered_targets,
        play::{activate, attack_with, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s = five_color_setup(&["Goblin Smuggler", "Gray Ogre", "Craw Wurm"]);
    let smuggler = s.force_permanent_on_battlefield(0, "Goblin Smuggler");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.force_permanent_on_battlefield(0, "Craw Wurm");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let blocker = s.force_permanent_on_battlefield(1, "Craw Wurm");
    // Haste: the Smuggler taps the turn it arrives.
    activate(&mut s, smuggler, 0);
    let mut offered = offered_targets(&s);
    offered.sort_by_key(|target| format!("{target:?}"));
    let mut wanted = vec![Target::Permanent(ogre), Target::Permanent(theirs)];
    wanted.sort_by_key(|target| format!("{target:?}"));
    assert_eq!(offered, wanted);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let mut illegal = s.clone();
    crate::support::game::until_end_of_turn(
        &mut illegal,
        ogre,
        managym::state::effect::Modification::pump(1, 0),
    );
    settle(&mut illegal);
    assert!(!illegal.game().cant_be_blocked(ogre));
    settle(&mut s);
    crate::support::game::until_end_of_turn(
        &mut s,
        ogre,
        managym::state::effect::Modification::pump(1, 0),
    );
    assert!(s.game().cant_be_blocked(ogre));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    let blocks = crate::walk_block_declaration(&mut s);
    assert!(
        blocks.iter().all(|(_, attackers)| attackers.is_empty()),
        "{blocks:?}"
    );
    assert!(blocks.iter().any(|(who, _)| *who == blocker), "{blocks:?}");
}

/// "Whenever you gain life, put a +1/+1 counter on this creature. As long as
/// you have 25 or more life, this creature has double strike": gaining to 25
/// grants double strike at once, and damage below 25 removes it, with the
/// cached characteristics read before each change.
#[test]
fn foundations_5f_twinblade_paladin() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{counters, keywords},
        play::{activate, cast, settle, spend_colorless},
    };
    use managym::state::{
        card::Keyword,
        game_object::{PlayerId, Target},
    };
    let mut s = five_color_setup(&["Twinblade Paladin", "Vampire Neonate", "Lightning Bolt"]);
    let paladin = s.force_permanent_on_battlefield(0, "Twinblade Paladin");
    let neonate = s.force_permanent_on_battlefield(0, "Vampire Neonate");
    clear_summoning_sickness(&mut s, neonate);
    s.game_mut().state.players[0].life = 24;
    assert!(!keywords(&s, paladin).has(Keyword::DoubleStrike));

    activate(&mut s, neonate, 0);
    spend_colorless(&mut s);
    // The drain resolves; the gain's trigger waits on the stack.
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(0), 25);
    assert!(keywords(&s, paladin).has(Keyword::DoubleStrike));
    settle(&mut s);
    assert_eq!(counters(&s, paladin), 1);
    assert_eq!(s.game().characteristics(paladin).pt(), (4, 4));

    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!(s.life(0), 22);
    assert!(!keywords(&s, paladin).has(Keyword::DoubleStrike));
}

#[test]
fn twinblade_paladin_losing_double_strike_misses_the_regular_damage_step() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{keywords, permanent},
        play::{attack_with_group, cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{card::Keyword, player::ManaPayment},
    };
    let mut s = five_color_setup(&[
        "Twinblade Paladin",
        "Youthful Knight",
        "Gray Ogre",
        "Sorin's Thirst",
        "Hill Giant",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let paladin = s.force_permanent_on_battlefield(0, "Twinblade Paladin");
    let knight = s.force_permanent_on_battlefield(1, "Youthful Knight");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().state.players[0].life = 25;
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[knight, ogre]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. } if *blocker == paladin && *attacker == ogre),
    );
    // The Ogre must survive the Paladin's first hit for the regular damage step.
    // Use a fresh 2/5 Ogre via a fixture toughness boost before that hit.
    crate::support::game::until_end_of_turn(
        &mut s,
        ogre,
        managym::state::effect::Modification::pump(0, 3),
    );
    s.advance_until(
        |s| {
            s.game()
                .state
                .combat
                .as_ref()
                .is_some_and(|combat| combat.in_first_strike_damage_step())
        },
        "missing priority after first-strike combat damage".into(),
    );
    s.assert_life(0, 23);
    assert!(!keywords(&s, paladin).has(Keyword::DoubleStrike));
    assert_eq!(permanent(&s, ogre).damage, 3);
    let mut restored = s.clone();
    restored.set_player_mana_pool(0, "BB");
    restored.pass_priority();
    let thirst = force_new_card_in_hand(&mut restored, 0, "Sorin's Thirst");
    cast_card(&mut restored, thirst);
    assert!(restored.choose_target(Target::Permanent(giant)));
    settle(&mut restored);
    restored.assert_life(0, 25);
    assert!(keywords(&restored, paladin).has(Keyword::DoubleStrike));
    restored.advance_to_active_step(1, StepKind::PostcombatMain);
    assert!(restored.game().state.permanents[ogre].is_none());

    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert_eq!(permanent(&s, ogre).damage, 3);
    assert_eq!(permanent(&s, paladin).damage, 2);
}

#[test]
fn twinblade_paladin_gaining_double_strike_between_damage_steps_hits_only_once() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        inspect::{counters, keywords},
        play::{attack_with_group, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
        },
    };
    let mut s = five_color_setup(&["Twinblade Paladin", "Healer's Hawk"]);
    let paladin = s.force_permanent_on_battlefield(0, "Twinblade Paladin");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    until_end_of_turn(
        &mut s,
        hawk,
        Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
    );
    for id in [paladin, hawk] {
        clear_summoning_sickness(&mut s, id);
    }
    s.game_mut().state.players[0].life = 24;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[paladin, hawk]);
    s.advance_until(
        |s| {
            s.game()
                .state
                .combat
                .as_ref()
                .is_some_and(|combat| combat.in_first_strike_damage_step())
        },
        "missing priority after first-strike combat damage".into(),
    );
    s.assert_life(0, 25);
    s.assert_life(1, 19);
    assert!(keywords(&s, paladin).has(Keyword::DoubleStrike));
    settle(&mut s);
    assert_eq!(counters(&s, paladin), 1);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 15);
}

#[test]
fn twinblade_paladin_dies_before_its_simultaneous_life_gain_trigger_resolves() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{card_of, zone_of},
        play::{attack_with_group, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&["Twinblade Paladin", "Healer's Hawk", "Hill Giant"]);
    let paladin = s.force_permanent_on_battlefield(0, "Twinblade Paladin");
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let card = card_of(&s, paladin);
    s.force_permanent_on_battlefield(1, "Hill Giant");
    for id in [paladin, hawk] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[paladin, hawk]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 21);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Drakuseth's attack trigger deals 4 damage to one target and 3 to each
/// of up to two other targets: the primary target is never offered again,
/// and with 16 creatures a side plus both players each clause is still one
/// short sequence of choices.
#[test]
fn drakuseth_target_relation_keeps_its_secondary_targets_distinct() {
    use crate::support::{
        game::{clear_summoning_sickness, deck, Scenario},
        inspect::offered_targets,
        play::{attack_with, pass_until},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::PlayerId,
    };
    // Enough Ogres for 16 a side beyond the opening hand.
    let cards = deck(&[
        ("Mountain", 10),
        ("Gray Ogre", 30),
        ("Hill Giant", 2),
        ("Drakuseth, Maw of Flames", 1),
    ]);
    let mut s = Scenario::new(cards.clone(), cards, 161);
    s.advance_to_active_step(0, StepKind::Main);
    let drakuseth = s.force_permanent_on_battlefield(0, "Drakuseth, Maw of Flames");
    clear_summoning_sickness(&mut s, drakuseth);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogres: Vec<_> = (0..16)
        .flat_map(|_| {
            [
                s.force_permanent_on_battlefield(0, "Gray Ogre"),
                s.force_permanent_on_battlefield(1, "Gray Ogre"),
            ]
        })
        .collect();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, drakuseth);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    // Drakuseth, the Giant, 32 Ogres and both players (16 friendly + 16 enemy Ogres fold).
    assert_eq!(
        crate::support::inspect::offered_targets_with_aliases(&s).len(),
        36
    );
    let opponent = Target::Player(PlayerId(1));
    assert!(s.choose_target(opponent));
    let secondary = crate::support::inspect::offered_targets_with_aliases(&s);
    assert_eq!(secondary.len(), 35);
    assert!(!secondary.contains(&opponent));
    assert!(s.choose_target(Target::Permanent(giant)));
    let last = crate::support::inspect::offered_targets_with_aliases(&s);
    assert!(!last.contains(&opponent) && !last.contains(&Target::Permanent(giant)));
    let enemy_ogre_target = offered_targets(&s)
        .into_iter()
        .find(|t| matches!(t, Target::Permanent(id) if ogres.iter().skip(1).step_by(2).any(|o| o == id)))
        .unwrap();
    let Target::Permanent(killed_ogre) = enemy_ogre_target else {
        unreachable!()
    };
    assert!(s.choose_target(enemy_ogre_target));
    let life = s.life(1);
    settle(&mut s);
    assert_eq!(s.life(1), life - 4);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(s.game().state.permanents[killed_ogre].is_none());
    let surviving_ogre = ogres
        .iter()
        .skip(1)
        .step_by(2)
        .copied()
        .find(|&o| o != killed_ogre)
        .unwrap();
    assert!(s.game().state.permanents[surviving_ogre].is_some());
}

#[test]
fn drakuseth_keeps_attacking_after_its_attack_trigger_removes_the_planeswalker() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::{card_of, now, zone_of},
        play::{choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::{combat::AttackTarget, turn::StepKind},
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&[
        "Drakuseth, Maw of Flames",
        "Liliana, Dreadhorde General",
        "Wind Drake",
    ]);
    let dragon = s.force_permanent_on_battlefield(0, "Drakuseth, Maw of Flames");
    let walker = s.force_permanent_on_battlefield(1, "Liliana, Dreadhorde General");
    let walker_card = card_of(&s, walker);
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let blocker = s.force_permanent_on_battlefield(1, "Wind Drake");
    clear_summoning_sickness(&mut s, dragon);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let defender = now(&s, walker_card);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(target)), .. } if *permanent == dragon && *target == defender),
    );
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(walker)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, walker_card), Some(ZoneType::Graveyard));
    assert_eq!(
        s.game()
            .state
            .combat
            .as_ref()
            .unwrap()
            .attackers()
            .collect::<Vec<_>>(),
        [dragon]
    );
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let mut blocked = s.clone();
    blocked.declare_block();
    blocked.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(blocked.game().state.permanents[blocker].is_none());
    s.decline_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
}

#[test]
fn angel_of_vitality_replaces_lifelink_before_damage_commits() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, choose_mode, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = five_color_setup(&["Healer's Hawk", "Angel of Vitality", "The Wind Crystal"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let angel = s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.force_permanent_on_battlefield(0, "The Wind Crystal");
    s.game_mut().state.players[0].life = 24;
    clear_summoning_sickness(&mut s, hawk);
    assert_eq!(s.game().characteristics(angel).pt(), (2, 2));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    pass_until(&mut s, ActionSpaceKind::Modal);
    s.assert_life(1, 20);
    let mut lives = Vec::new();
    for mode in 0..2 {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        branch.assert_life(1, 19);
        lives.push(branch.game().state.players[0].life);
        assert_eq!(branch.game().characteristics(angel).pt(), (4, 4));
    }
    lives.sort_unstable();
    assert_eq!(lives, [27, 28]);
}

/// Two Angels of Vitality commute, so the lifelink gain applies without a choice.
#[test]
fn two_angels_of_vitality_replace_lifelink_without_a_choice() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Healer's Hawk", "Angel of Vitality"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let angel = s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.game_mut().state.players[0].life = 24;
    clear_summoning_sickness(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 19);
    s.assert_life(0, 27);
    assert_eq!(s.game().characteristics(angel).pt(), (4, 4));
}

#[test]
fn angel_of_vitality_crosses_its_toughness_threshold_during_combat() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        inspect::{card_of, permanent, zone_of},
        play::{attack_with_group, cast, choose, pass_until},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            game_object::PlayerId,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&[
        "Angel of Vitality",
        "Healer's Hawk",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let angel = s.force_permanent_on_battlefield(0, "Angel of Vitality");
    let angel_card = card_of(&s, angel);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
    );
    for attacker in [angel, hawk] {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.game_mut().state.players[0].life = 24;
    assert_eq!(s.game().characteristics(angel).pt(), (2, 2));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[angel, hawk]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. } if *blocker == ogre && *attacker == angel),
    );
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, 26);
    assert_eq!(s.game().characteristics(angel).pt(), (4, 4));
    assert_eq!(permanent(&s, angel).damage, 2);

    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(zone_of(&s, angel_card), Some(ZoneType::Graveyard));
}

#[test]
fn angel_of_vitality_threshold_uses_current_life_with_a_non_twenty_start() {
    for (start, expected) in [(24, (2, 2)), (25, (4, 4)), (30, (4, 4))] {
        let mut s = five_color_setup(&["Angel of Vitality"]);
        s.game_mut().state.players[0].life = start;
        let angel = crate::support::play::enter_and_settle(&mut s, "Angel of Vitality");
        let angel = crate::support::inspect::permanent_of(&s, angel).unwrap();
        assert_eq!(s.game().characteristics(angel).pt(), expected);
    }
}

#[test]
fn angel_of_vitality_moves_elenda_across_each_life_threshold() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    use managym::{flow::turn::StepKind, state::card::Keyword};

    for (life, before, after, had_menace) in [(19, 4, 5, false), (28, 5, 10, true)] {
        let mut s = five_color_setup(&[
            "Elenda, Saint of Dusk",
            "Angel of Vitality",
            "Healer's Hawk",
        ]);
        let elenda = s.force_permanent_on_battlefield(0, "Elenda, Saint of Dusk");
        s.force_permanent_on_battlefield(0, "Angel of Vitality");
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        clear_summoning_sickness(&mut s, hawk);
        s.game_mut().state.players[0].life = life;
        let view = s.game().characteristics(elenda);
        assert_eq!(view.pt(), (before, before));
        assert_eq!(view.keywords.has(Keyword::Menace), had_menace);

        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, hawk);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(0, life + 2);
        s.assert_life(1, 19);
        let view = s.game().characteristics(elenda);
        assert_eq!(view.pt(), (after, after));
        assert!(view.keywords.has(Keyword::Menace));
    }
}

/// Colossus Hammer gives the equipped creature +10/+10 and removes flying,
/// both ending when the Hammer is destroyed.
#[test]
fn colossus_hammer_grows_the_creature_and_takes_its_flying_until_it_leaves() {
    use crate::support::{inspect::keywords, play::equip_hammer};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Colossus Hammer", "Wind Drake"]);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    assert!(keywords(&s, drake).has(Keyword::Flying));
    equip_hammer(&mut s, hammer, drake);
    assert_eq!(s.game().characteristics(drake).pt(), (12, 12));
    assert!(!keywords(&s, drake).has(Keyword::Flying));
    let card = crate::support::inspect::card_of(&s, hammer);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().characteristics(drake).pt(), (2, 2));
    assert!(keywords(&s, drake).has(Keyword::Flying));
}

#[test]
fn colossus_hammer_removes_earlier_conditional_flying_but_not_a_later_grant() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield},
        inspect::keywords,
        play::{activate, attack_with, equip_hammer},
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};

    for grant_later in [false, true] {
        let mut s = five_color_setup(&[
            "Colossus Hammer",
            "Kitesail Corsair",
            "Ajani, Caller of the Pride",
        ]);
        let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
        let corsair = s.force_permanent_on_battlefield(0, "Kitesail Corsair");
        clear_summoning_sickness(&mut s, corsair);
        assert!(!keywords(&s, corsair).has(Keyword::Flying));
        equip_hammer(&mut s, hammer, corsair);
        assert_eq!(s.game().characteristics(corsair).pt(), (12, 11));
        assert!(!keywords(&s, corsair).has(Keyword::Flying));

        if grant_later {
            let ajani = enter_battlefield(&mut s, "Ajani, Caller of the Pride");
            activate(&mut s, ajani, 1);
            assert!(s.choose_target(Target::Permanent(corsair)));
            settle(&mut s);
            assert!(keywords(&s, corsair).has(Keyword::Flying));
        }
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, corsair);
        assert_eq!(keywords(&s, corsair).has(Keyword::Flying), grant_later);
        if !grant_later {
            let card = crate::support::inspect::card_of(&s, hammer);
            move_card(&mut s, card, ZoneType::Graveyard);
            assert!(keywords(&s, corsair).has(Keyword::Flying));
        }
    }
}

/// With Devout Decree's lone target gone, there is no scry (CR 608.2b).
#[test]
fn devout_decree_does_not_scry_when_its_target_is_gone() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, library_top, zone_of},
        play::{cast, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Devout Decree", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let top = library_top(&s, 0);
    let decree = cast(&mut s, "Devout Decree");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let target = card_of(&s, ogre);
    move_card(&mut s, target, ZoneType::Graveyard);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(library_top(&s, 0), top);
    assert_eq!(zone_of(&s, decree), Some(ZoneType::Graveyard));
}

/// CR 119.9 and 120.3g: separate lifelink sources count separately, even
/// in one combat batch. One source hitting several recipients counts once.
#[test]
fn pridemate_paladin_and_angel_count_lifelink_by_damage_source() {
    use crate::support::inspect::{counters, permanent_named};

    for split_damage in [false, true] {
        let s = crate::lifelink_combat(
            &[
                "Ajani's Pridemate",
                "Twinblade Paladin",
                "Angel of Vitality",
            ],
            split_damage,
        );
        let gains = if split_damage { 1 } else { 2 };
        s.assert_life(0, 22 + gains);
        s.assert_life(1, if split_damage { 19 } else { 18 });
        for name in ["Ajani's Pridemate", "Twinblade Paladin"] {
            assert_eq!(counters(&s, permanent_named(&s, name)), gains);
        }
    }
}

#[test]
fn pridemate_paladin_and_angel_apply_once_to_a_life_gain_amount() {
    use crate::support::{inspect::counters, play::enter_and_settle};
    use managym::state::game_object::PlayerId;
    let mut s = five_color_setup(&[
        "Ajani's Pridemate",
        "Twinblade Paladin",
        "Angel of Vitality",
        "Dazzling Angel",
        "Tribute to Hunger",
        "Hill Giant",
        "Gray Ogre",
    ]);
    let mate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
    let paladin = s.force_permanent_on_battlefield(0, "Twinblade Paladin");
    s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.force_permanent_on_battlefield(0, "Dazzling Angel");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_life(0, 22);
    assert_eq!(counters(&s, mate), 1);
    assert_eq!(counters(&s, paladin), 1);

    cast(&mut s, "Tribute to Hunger");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(0, 26);
    assert_eq!(counters(&s, mate), 2);
    assert_eq!(counters(&s, paladin), 2);
}

#[test]
fn agent_steals_the_creature_or_attachment_without_stealing_or_moving_the_others() {
    use crate::support::inspect::{card_of, permanent};
    use managym::state::game_object::{AttachmentTarget, PlayerId};

    for target_index in 0..3 {
        let mut s = five_color_setup(&[
            "Agent of Treachery",
            "Gray Ogre",
            "Pacifism",
            "Goldvein Pick",
        ]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let aura = s.force_permanent_on_battlefield(1, "Pacifism");
        let boots = s.force_permanent_on_battlefield(1, "Goldvein Pick");
        let host = Some(AttachmentTarget::Permanent(card_of(&s, ogre)));
        for id in [aura, boots] {
            s.game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .attached_to = host;
        }

        let target = [ogre, aura, boots][target_index];
        cast(&mut s, "Agent of Treachery");
        spend_colorless(&mut s);
        settle_until_target(&mut s, Target::Permanent(target));
        for id in [ogre, aura, boots] {
            assert_eq!(
                permanent(&s, id).controller,
                PlayerId(usize::from(id != target))
            );
        }
        assert_eq!(permanent(&s, aura).attached_to, host);
        assert_eq!(permanent(&s, boots).attached_to, host);
    }
}

#[test]
fn agent_does_not_change_the_owner_of_a_stolen_token() {
    use crate::support::inspect::card_of;
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Agent of Treachery", "Gray Ogre"]);
    let opponent = PlayerId(1);
    let token = s
        .game_mut()
        .create_token("token.soldier", opponent)
        .unwrap();
    assert_eq!(s.game().state[card_of(&s, token)].owner, opponent);
    let ogres = [
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
        s.force_permanent_on_battlefield(1, "Gray Ogre"),
    ];
    s.set_player_mana_pool(0, "15UUUUUU");
    for target in [ogres[0], ogres[1], token] {
        cast(&mut s, "Agent of Treachery");
        spend_colorless(&mut s);
        settle_until_target(&mut s, Target::Permanent(target));
    }
    assert_eq!(s.game().state[card_of(&s, token)].owner, opponent);
    let before = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, before + 9);
}

#[test]
fn brought_back_aura_can_enchant_hexproof_but_not_protection_or_a_simultaneous_arrival() {
    use crate::support::inspect::{card_of, permanent};
    use managym::state::{
        card::{Keyword, Keywords, SourceQuality, StaticAbility},
        mana::Color,
    };

    for hexproof_host in [false, true] {
        let mut s = five_color_setup(&["Brought Back", "Gray Ogre", "Pacifism"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre = card_of(&s, ogre);
        let aura = s.force_permanent_on_battlefield(0, "Pacifism");
        let aura = card_of(&s, aura);
        let ogre = move_card(&mut s, ogre, ZoneType::Graveyard);
        let aura = move_card(&mut s, aura, ZoneType::Graveyard);
        let protected = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let protected = card_of(&s, protected);
        s.game_mut().state[protected]
            .statics
            .push(StaticAbility::Protection(SourceQuality::Color(
                Color::White,
            )));
        let host = hexproof_host.then(|| {
            let id = s.force_permanent_on_battlefield(1, "Gray Ogre");
            let object = card_of(&s, id);
            s.game_mut().state[object].keywords = Keywords::of(&[Keyword::Hexproof]);
            object
        });
        cast(&mut s, "Brought Back");
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
        assert!(s.choose_target(Target::GraveyardCard(aura)));
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
        if let Some(host) = host {
            let aura = permanent_of(&s, aura).unwrap();
            assert_eq!(permanent(&s, aura).attached_object(), Some(host));
        } else {
            assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
        }
    }
}

/// Two lands are sacrificed on entry; with fewer than two others, Lotus Field
/// goes too (2019-07-12 ruling).
#[test]
fn lotus_field_sacrifices_two_lands_or_everything_it_has() {
    use crate::support::{
        game::five_color_setup,
        play::{enter_and_settle, resolve_everything},
    };

    let mut s = five_color_setup(&["Lotus Field"]);
    for land in ["Forest", "Island"] {
        s.force_permanent_on_battlefield(0, land);
    }
    enter_and_settle(&mut s, "Lotus Field");
    resolve_everything(&mut s);
    assert!(s.battlefield_permanents_named(0, "Forest").is_empty());
    assert!(s.battlefield_permanents_named(0, "Island").is_empty());
    let field = s.battlefield_permanents_named(0, "Lotus Field")[0];
    assert!(s.game().state.permanents[field].as_ref().unwrap().tapped);

    for others in [0, 1] {
        let mut s = five_color_setup(&["Lotus Field"]);
        if others == 1 {
            s.force_permanent_on_battlefield(0, "Forest");
        }
        enter_and_settle(&mut s, "Lotus Field");
        resolve_everything(&mut s);
        assert!(s.battlefield_permanents_named(0, "Forest").is_empty());
        assert!(s.battlefield_permanents_named(0, "Lotus Field").is_empty());
    }
}

#[test]
fn lotus_field_makes_three_of_one_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::can_cast,
    };

    let mut s = five_color_unfunded_setup(&["Lotus Field", "Divination", "Boros Charm"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Lotus Field");
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    let charm = force_new_card_in_hand(&mut s, 0, "Boros Charm");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, divination));
    assert!(!can_cast(&s, charm), "three of one color, not two colors");
}

/// Risen Reef puts a top-of-library land onto the battlefield tapped when the
/// player takes it; otherwise the card goes to hand with no second choice, no
/// reveal and nothing learned by the opponent (ruling 16c75d7c90bf).
#[test]
fn risen_reef_puts_a_land_onto_the_battlefield_or_into_hand() {
    use crate::support::{
        game::{five_color_setup, move_card, pin_library_top},
        inspect::{library_card, now, permanent_of, tapped, zone_of},
        play::{choose, pass_until, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::event::GameEvent,
        state::zone::ZoneType,
    };

    let enter = |top: &str| {
        let mut s = five_color_setup(&["Risen Reef", "Forest", "Gray Ogre"]);
        let top = pin_library_top(&mut s, 0, &[top])[0];
        let reef = library_card(&s, 0, "Risen Reef");
        move_card(&mut s, reef, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        resolve_top(&mut s);
        (s, top)
    };
    let no_reveal = |s: &crate::support::game::Scenario| {
        !s.game()
            .state
            .events
            .iter()
            .any(|e| matches!(e, GameEvent::CardRevealed { .. }))
    };

    let (mut s, top) = enter("Forest");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top);
    settle(&mut s);
    let land = permanent_of(&s, now(&s, top)).expect("land entered");
    assert!(tapped(&s, land));

    let (mut s, top) = enter("Forest");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(
        no_reveal(&s),
        "the opponent learns nothing about the card: {:?}",
        s.game().state.events
    );

    let (mut s, top) = enter("Gray Ogre");
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
    assert!(no_reveal(&s), "the opponent learns nothing about the card");
}

/// With nothing in the library the trigger does nothing.
#[test]
fn risen_reef_with_an_empty_library_does_nothing() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{library, library_card},
        play::{resolve_top, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Risen Reef"]);
    let reef = library_card(&s, 0, "Risen Reef");
    for card in library(&s, 0) {
        if card != reef {
            move_card(&mut s, card, ZoneType::Exile);
        }
    }
    move_card(&mut s, reef, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_top(&mut s);
    settle(&mut s);
    assert!(library(&s, 0).is_empty());
}

/// Each Elemental entering triggers every Reef already on the battlefield, so
/// a second Reef entering triggers both (XMage
/// `croakingCounterPartCountsForTrigger`): one trigger, then two.
#[test]
fn risen_reef_triggers_for_each_elemental_that_enters() {
    use crate::support::{
        game::{five_color_setup, move_from_library, pin_library_top},
        inspect::hand,
        play::{resolve_top, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Risen Reef", "Risen Reef", "Gray Ogre"]);
    pin_library_top(&mut s, 0, &["Gray Ogre"; 3]);
    let before = hand(&s, 0).len();
    move_from_library(&mut s, 0, "Risen Reef", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    move_from_library(&mut s, 0, "Risen Reef", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 3);
}

/// Veil of Summer resolved by seat 0 after seat 1 cast `provocation`.
fn veiled(provocation: Option<&str>) -> (crate::support::game::Scenario, usize) {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, cast_card, settle, spend_colorless};
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Veil of Summer",
        "Dark Ritual",
        "Lightning Bolt",
        "Counterspell",
        "Gray Ogre",
    ]);
    for name in provocation.into_iter().flat_map(|names| names.split('+')) {
        s.pass_priority();
        let card = crate::support::game::force_new_card_in_hand(&mut s, 1, name);
        cast_card(&mut s, card);
        if name == "Lightning Bolt" {
            s.choose_target(managym::state::game_object::Target::Player(PlayerId(0)));
        }
        spend_colorless(&mut s);
        settle(&mut s);
    }
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    cast(&mut s, "Veil of Summer");
    spend_colorless(&mut s);
    settle(&mut s);
    let drawn = s.game().state.zones.size(ZoneType::Hand, PlayerId(0)) - hand;
    (s, drawn)
}

#[test]
fn veil_of_summer_draws_only_after_an_opponents_blue_or_black_spell() {
    // The cast Veil came into the hand and left it, so the net is the draw.
    assert_eq!(veiled(None).1, 0);
    assert_eq!(veiled(Some("Lightning Bolt")).1, 0);
    assert_eq!(veiled(Some("Dark Ritual")).1, 1);
    assert_eq!(veiled(Some("Dark Ritual+Dark Ritual")).1, 1);
}

#[test]
fn veil_of_summer_gives_you_and_your_permanents_hexproof_from_blue_and_black() {
    use crate::support::play::{cast_card, spend_colorless};
    use managym::state::game_object::{PlayerId, Target};

    let (mut s, _) = veiled(None);
    s.pass_priority();
    let bolt = crate::support::game::force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    // Hexproof from blue and black leaves red targets alone.
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    spend_colorless(&mut s);
}

#[test]
fn veil_of_summer_keeps_later_spells_from_being_countered() {
    use crate::support::play::{cast, cast_card, settle, spend_colorless};
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;

    let (mut s, _) = veiled(None);
    cast(&mut s, "Lightning Bolt");
    s.choose_target(Target::Player(PlayerId(1)));
    spend_colorless(&mut s);
    let bolt = *s
        .game()
        .state
        .stack_objects
        .last()
        .map(|o| match o {
            managym::state::stack_object::StackObject::Spell(spell) => &spell.object,
            _ => panic!("a spell"),
        })
        .unwrap();
    s.pass_priority();
    let counter = crate::support::game::force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    // A counter may still target the spell; it just does nothing to it.
    s.choose_target(Target::StackSpell(bolt));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 17);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Graveyard, PlayerId(1)),
        1
    );
}

#[test]
fn veil_of_summer_stops_black_targets_on_you_and_your_creatures() {
    use crate::support::game::{five_color_setup, force_new_card_in_hand};
    use crate::support::play::{cast, cast_card, settle, spend_colorless};
    use managym::state::game_object::{PlayerId, Target};

    let mut s = five_color_setup(&["Veil of Summer", "Duress", "Fatal Push", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Veil of Summer");
    spend_colorless(&mut s);
    settle(&mut s);
    let blade = force_new_card_in_hand(&mut s, 1, "Fatal Push");
    s.pass_priority();
    cast_card(&mut s, blade);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(theirs)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    // The protection ended at cleanup.
    s.set_player_mana_pool(1, "BB");
    let duress = force_new_card_in_hand(&mut s, 1, "Duress");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, duress);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
}

#[test]
fn veil_of_summer_does_nothing_if_countered() {
    use crate::support::game::{five_color_setup, force_new_card_in_hand};
    use crate::support::play::{cast, cast_card, settle, spend_colorless};
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::stack_object::StackObject;

    let mut s = five_color_setup(&["Veil of Summer", "Counterspell"]);
    cast(&mut s, "Veil of Summer");
    spend_colorless(&mut s);
    let Some(StackObject::Spell(veil)) = s.game().state.stack_objects.last() else {
        panic!("Veil is on the stack");
    };
    let veil = veil.object;
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.pass_priority();
    cast_card(&mut s, counter);
    s.choose_target(Target::StackSpell(veil));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s
        .game()
        .state
        .effects
        .on_player(PlayerId(0))
        .next()
        .is_none());
}

/// Cavalier of Dawn destroys the chosen nonland permanent and its controller
/// gets the Golem; its death returns an artifact card from your graveyard.
#[test]
fn cavalier_of_dawn_gives_the_destroyed_permanents_controller_a_golem_and_recurs_an_artifact() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{enter_until_target, move_and_settle},
    };
    let mut s = five_color_setup(&["Cavalier of Dawn", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Cavalier of Dawn");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(s.battlefield_permanents_named(1, "Golem Token").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Golem Token").is_empty());

    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    let ring = move_and_settle(&mut s, ring, ZoneType::Graveyard);
    let id = s.battlefield_permanents_named(0, "Cavalier of Dawn")[0];
    let card = crate::support::inspect::card_of(&s, id);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, ring), Some(ZoneType::Hand));
}

/// 2025-02-07: the enters ability may go on the stack with no target; nothing is
/// destroyed and no Golem is created even though a legal target exists.
#[test]
fn cavalier_of_dawn_enters_ability_may_be_put_on_the_stack_without_a_target() {
    use crate::support::play::{choose, enter_until_target};
    let mut s = five_color_setup(&["Cavalier of Dawn", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Cavalier of Dawn");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some());
    assert!(s.battlefield_permanents_named(1, "Golem Token").is_empty());
    assert!(s.battlefield_permanents_named(0, "Golem Token").is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Cavalier of Dawn").len(),
        1
    );
}

/// Ruling: an indestructible target survives, yet its controller still gets the Golem.
#[test]
fn cavalier_of_dawn_gives_a_golem_even_when_the_target_is_indestructible() {
    use crate::support::play::enter_until_target;
    let mut s = five_color_setup(&["Cavalier of Dawn", "Darksteel Colossus"]);
    let colossus = s.force_permanent_on_battlefield(1, "Darksteel Colossus");
    enter_until_target(&mut s, "Cavalier of Dawn");
    assert!(s.choose_target(Target::Permanent(colossus)));
    settle(&mut s);
    assert!(s.game().state.permanents[colossus].is_some());
    assert_eq!(s.battlefield_permanents_named(1, "Golem Token").len(), 1);
}
