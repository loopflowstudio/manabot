//! Tests for cards filed in `src/mbs.rs`, in card order.

use crate::support::{
    game::{five_color_setup, set_counters},
    inspect::{counters_of, owned_card, zone_of},
    play::{cast, choose_mode, settle},
};
use managym::state::{permanent::CounterKind, zone::ZoneType};

/// CR 122.1a, 704.5f, 704.5q: -1/-1 counters shrink every creature, a 0/0
/// dies, opposing counters annihilate in pairs, and the spell shuffles
/// itself into its owner's library instead of reaching the graveyard.
#[test]
fn black_sun_s_zenith_shrinks_every_creature_and_shuffles_itself_away() {
    let mut s = five_color_setup(&["Black Sun's Zenith", "Gray Ogre", "Craw Wurm"]);
    let plain = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let grown = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let partial = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(0, "Craw Wurm");
    set_counters(&mut s, grown, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, partial, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    let zenith = owned_card(&s, 0, "Black Sun's Zenith");
    let library = s.zone_size(0, ZoneType::Library);

    s.set_player_mana_pool(0, "BB2");
    cast(&mut s, "Black Sun's Zenith");
    choose_mode(&mut s, 2);
    settle(&mut s);

    assert!(s.game().state.permanents[plain].is_none(), "0/0 dies");
    for (id, plus, minus, pt) in [
        (grown, 0, 0, (2, 2)),
        (partial, 0, 1, (1, 1)),
        (wurm, 0, 2, (4, 2)),
    ] {
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), plus);
        assert_eq!(counters_of(&s, id, CounterKind::MinusOneMinusOne), minus);
        let view = s.game().characteristics(id);
        assert_eq!((view.power, view.toughness), pt);
    }
    assert_eq!(zone_of(&s, zenith), Some(ZoneType::Library));
    s.assert_zone_size(0, ZoneType::Library, library);
    s.assert_zone_size(0, ZoneType::Graveyard, 0);
}

/// Massacre Wurm's entry shrinks only opposing creatures, and each that dies
/// in the same state-based event makes its controller lose 2 life, including
/// a creature the opponent controls but does not own.
#[test]
fn massacre_wurm_drains_the_controller_of_each_opposing_creature_that_dies() {
    use crate::support::game::enters_battlefield_with_triggers;
    let mut s = five_color_setup(&[
        "Massacre Wurm",
        "Savannah Lions",
        "Gray Ogre",
        "Hill Giant",
        "Agent of Treachery",
    ]);
    s.force_permanent_on_battlefield(1, "Savannah Lions");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    // The opponent's Agent of Treachery takes player 0's Ogre.
    let stolen = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enters_battlefield_with_triggers(&mut s, 1, "Agent of Treachery");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(s.choose_target(managym::state::target::Target::Permanent(stolen)));
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[stolen]
            .as_ref()
            .unwrap()
            .controller,
        managym::state::game_object::PlayerId(1)
    );
    let mine = s.force_permanent_on_battlefield(0, "Savannah Lions");
    enters_battlefield_with_triggers(&mut s, 0, "Massacre Wurm");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert!(s.game().state.permanents[stolen].is_none());
    assert_eq!(s.game().characteristics(giant).pt(), (1, 1));
    assert_eq!(s.game().characteristics(mine).pt(), (2, 1));
    s.assert_life(1, 14);
    s.assert_life(0, 20);
}

#[test]
fn massacre_wurm_shrinks_only_creatures_present_when_its_trigger_resolves() {
    use crate::support::{game::enters_battlefield_with_triggers, play::stack_departures};
    let mut s = five_color_setup(&["Massacre Wurm", "Hill Giant"]);
    let early = s.force_permanent_on_battlefield(1, "Hill Giant");
    enters_battlefield_with_triggers(&mut s, 0, "Massacre Wurm");
    stack_departures(&mut s);
    settle(&mut s);
    let late = s.force_permanent_on_battlefield(1, "Hill Giant");
    assert_eq!(s.game().characteristics(early).pt(), (1, 1));
    assert_eq!(s.game().characteristics(late).pt(), (3, 3));
}

#[test]
fn massacre_wurm_sees_simultaneous_deaths_but_not_before_a_lethal_loss_ends_the_game() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with_group, pass_until},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::player::ManaPayment,
    };
    let mut s = five_color_setup(&[
        "Massacre Wurm",
        "Gray Ogre",
        "Runeclaw Bear",
        "Day of Judgment",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let wurm = s.force_permanent_on_battlefield(0, "Massacre Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut wiped = s.clone();
    cast(&mut wiped, "Day of Judgment");
    settle(&mut wiped);
    assert!(wiped.game().state.permanents[wurm].is_none());
    assert!(wiped.game().state.permanents[ogre].is_none());
    wiped.assert_life(1, 18);

    let unblocked = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    s.game_mut().state.players[0].life = 2;
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    for id in [ogre, unblocked] {
        clear_summoning_sickness(&mut s, id);
    }
    attack_with_group(&mut s, &[ogre, unblocked]);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    crate::support::play::choose(
        &mut s,
        |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. } if *blocker == wurm && *attacker == ogre),
    );
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    assert_eq!(s.game().winner_index(), Some(1));
    use managym::flow::event::{DamageTarget, GameEvent};
    assert!(s.game().state.events.iter().any(|event| {
        matches!(event, GameEvent::DamageDealt {
            target: DamageTarget::Permanent(target), amount: 6, combat: true, ..
        } if *target == ogre)
    }));
    assert!(s.game().state.stack_objects.is_empty());
    s.assert_life(1, 20);
}

#[test]
fn slagstorm_mode_damages_each_creature_or_each_player_in_one_batch() {
    use crate::support::inspect::permanent;
    use managym::state::player::ManaPayment;

    // Mode 0: 3 damage to every creature.
    let mut s = five_color_setup(&["Slagstorm", "Gray Ogre", "Craw Wurm"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Craw Wurm");
    cast(&mut s, "Slagstorm");
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[ours].is_none());
    assert_eq!(permanent(&s, theirs).damage, 3);
    assert_eq!((s.life(0), s.life(1)), (20, 20));

    // Mode 1: 3 damage to each player in one batch.
    let mut s = five_color_setup(&["Slagstorm", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Slagstorm");
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).damage, 0);
    assert_eq!((s.life(0), s.life(1)), (17, 17));
}

#[test]
fn countered_black_sun_s_zenith_goes_to_the_graveyard_without_shrinking_creatures() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters_of, zone_of},
        play::{cast_card, settle},
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType};

    let mut s = five_color_setup(&["Black Sun's Zenith", "Counterspell", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let zenith = force_new_card_in_hand(&mut s, 0, "Black Sun's Zenith");
    cast_card(&mut s, zenith);
    choose_mode(&mut s, 1);
    crate::counter_pending_spell(&mut s, zenith, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, zenith), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 0);
}

mod inkmoth_nexus {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_setup, set_counters, until_end_of_turn, Scenario,
        },
        inspect::{counters_of, keywords},
        play::{activate, attack_with, cast, pass_until, resolve_top, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::{PermanentId, PlayerId, Target},
        permanent::CounterKind,
    };

    pub fn animate(s: &mut Scenario, nexus: PermanentId) {
        s.set_player_mana_pool(0, "1");
        activate(s, nexus, 0);
        resolve_top(s);
    }

    fn board(extra: &[&str]) -> (Scenario, PermanentId) {
        let mut names = vec!["Inkmoth Nexus"];
        names.extend(extra);
        let mut s = five_color_setup(&names);
        let nexus = s.force_permanent_on_battlefield(0, "Inkmoth Nexus");
        clear_summoning_sickness(&mut s, nexus);
        (s, nexus)
    }

    fn poison(s: &Scenario) -> i32 {
        s.game().state.players[1].counters.get(CounterKind::Poison)
    }

    fn gains(s: &mut Scenario, id: PermanentId, keywords: &[Keyword]) {
        until_end_of_turn(s, id, Modification::AddKeywords(Keywords::of(keywords)));
    }

    /// CR 120.3b, 702.90b: poison instead of life loss, and the tenth counter
    /// loses (CR 704.5c).
    #[test]
    fn unblocked_infect_gives_poison_and_no_life_loss() {
        for before in [0, 9] {
            let (mut s, nexus) = board(&[]);
            s.game_mut().state.players[1]
                .counters
                .change(CounterKind::Poison, before);
            animate(&mut s, nexus);
            assert!(keywords(&s, nexus).has(Keyword::Infect));
            pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
            attack_with(&mut s, nexus);
            for _ in 0..8 {
                if s.game().is_game_over() || s.current_step() == StepKind::PostcombatMain {
                    break;
                }
                s.advance_default_action();
            }
            assert_eq!(poison(&s), before + 1);
            assert_eq!(s.life(1), 20);
            assert_eq!(s.game().state.turn.history[1].life_lost, 0);
            assert_eq!(s.game().is_game_over(), before == 9);
        }
    }

    /// CR 120.3d, 702.90c: a damaged creature gets -1/-1 counters and no
    /// marked damage. Infect with wither is one set of them, lifelink still
    /// gains, and a pump counts.
    #[test]
    fn infect_damage_to_a_blocker_is_counters() {
        let (mut s, nexus) = board(&["Giant Spider"]);
        let spider = s.force_permanent_on_battlefield(1, "Giant Spider");
        animate(&mut s, nexus);
        gains(&mut s, nexus, &[Keyword::Wither, Keyword::Lifelink]);
        until_end_of_turn(&mut s, nexus, Modification::pump(2, 0));
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, nexus);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        s.advance_to_step(StepKind::PostcombatMain);
        assert_eq!(counters_of(&s, spider, CounterKind::MinusOneMinusOne), 3);
        assert_eq!(
            s.game().state.permanents[spider].as_ref().unwrap().damage,
            0
        );
        assert_eq!(s.life(0), 23);
        assert_eq!(poison(&s), 0);
    }

    /// CR 702.90b: infect is read as damage is dealt, so an attacker that has
    /// since lost it costs life.
    #[test]
    fn infect_lost_after_attacking_deals_ordinary_damage() {
        let (mut s, nexus) = board(&[]);
        animate(&mut s, nexus);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, nexus);
        until_end_of_turn(&mut s, nexus, Modification::LoseAllAbilities);
        s.advance_to_step(StepKind::PostcombatMain);
        assert_eq!(s.life(1), 19);
        assert_eq!(poison(&s), 0);
    }

    /// CR 615.1: prevented infect damage gives nothing.
    #[test]
    fn prevented_infect_damage_gives_no_poison() {
        let (mut s, nexus) = board(&["Darkness"]);
        animate(&mut s, nexus);
        s.set_player_mana_pool(0, "B");
        cast(&mut s, "Darkness");
        settle(&mut s);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, nexus);
        s.advance_to_step(StepKind::PostcombatMain);
        assert_eq!(s.life(1), 20);
        assert_eq!(poison(&s), 0);
    }

    /// CR 120.3c: infect damage to a planeswalker removes loyalty.
    #[test]
    fn infect_damage_to_a_planeswalker_removes_loyalty() {
        let mut s = five_color_setup(&["Goblin Sharpshooter", "Chandra, Spark Hunter"]);
        let shooter = s.force_permanent_on_battlefield(0, "Goblin Sharpshooter");
        clear_summoning_sickness(&mut s, shooter);
        gains(&mut s, shooter, &[Keyword::Infect]);
        let chandra = s.force_permanent_on_battlefield(1, "Chandra, Spark Hunter");
        set_counters(&mut s, chandra, CounterKind::Loyalty, 4);
        activate(&mut s, shooter, 0);
        assert!(s.choose_target(Target::Permanent(chandra)));
        settle(&mut s);
        assert_eq!(counters_of(&s, chandra, CounterKind::Loyalty), 3);
        assert_eq!(counters_of(&s, chandra, CounterKind::MinusOneMinusOne), 0);
        assert_eq!(poison(&s), 0);
    }

    /// CR 702.90a: any damage from a source with infect, not only combat.
    #[test]
    fn gained_infect_applies_to_noncombat_damage() {
        let mut s = five_color_setup(&["Goblin Sharpshooter"]);
        let shooter = s.force_permanent_on_battlefield(0, "Goblin Sharpshooter");
        clear_summoning_sickness(&mut s, shooter);
        gains(&mut s, shooter, &[Keyword::Infect]);
        activate(&mut s, shooter, 0);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(poison(&s), 1);
        assert_eq!(s.life(1), 20);
    }
}

/// 2011-06-01 rulings: if it entered this turn and is not a creature it
/// can be tapped for mana, and once a creature it can't attack or be
/// tapped for mana. Controlled since the turn began, it can do both.
#[test]
fn inkmoth_nexus_summoning_sickness_binds_only_while_it_is_a_creature() {
    use crate::support::play::offers_attack;
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, move_to_hand},
        inspect::can_cast,
        play::play_land,
    };
    use inkmoth_nexus::animate;

    let mut s = five_color_unfunded_setup(&["Inkmoth Nexus", "Sol Ring"]);
    let ring = move_to_hand(&mut s, "Sol Ring");
    let nexus = play_land(&mut s, "Inkmoth Nexus");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ring), "the new land pays {{1}}");
    animate(&mut s, nexus);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ring), "a new creature can't tap for mana");
    assert!(!offers_attack(&mut s, nexus));

    let mut s = five_color_unfunded_setup(&["Inkmoth Nexus", "Sol Ring"]);
    let ring = move_to_hand(&mut s, "Sol Ring");
    let nexus = s.force_permanent_on_battlefield(0, "Inkmoth Nexus");
    clear_summoning_sickness(&mut s, nexus);
    animate(&mut s, nexus);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ring));
    assert!(offers_attack(&mut s, nexus));
}

/// 2011-06-01 rulings: the creature's controller takes the land without
/// tapping or untapping it, and "you" is whoever controls it now.
#[test]
fn contested_war_zone_changes_hands_on_combat_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Contested War Zone", "Gray Ogre"]);
    let zone = s.force_permanent_on_battlefield(1, "Contested War Zone");
    s.game_mut().state.permanents[zone].as_mut().unwrap().tapped = true;
    let ogres = [0, 1].map(|player| s.force_permanent_on_battlefield(player, "Gray Ogre"));
    for ogre in ogres {
        clear_summoning_sickness(&mut s, ogre);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogres[0]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Contested War Zone"),
        [zone]
    );
    assert!(s.game().state.permanents[zone].as_ref().unwrap().tapped);

    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, ogres[1]);
    s.advance_to_active_step(1, StepKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Contested War Zone"),
        [zone]
    );
}

/// 2011-06-01 ruling: every attacking creature gets +1/+0, whoever's it is.
#[test]
fn contested_war_zone_pumps_all_attackers() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, choose, settle, spend_colorless},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};

    let mut s = five_color_setup(&["Contested War Zone", "Gray Ogre"]);
    let zone = s.force_permanent_on_battlefield(1, "Contested War Zone");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.set_player_mana_pool(1, "1");
    s.pass_priority();
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == zone),
    );
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
}

/// Green Sun's Zenith finds a green creature of mana value X or less and ends
/// up in its owner's library, even when it finds nothing.
#[test]
fn green_suns_zenith_searches_up_to_x_and_shuffles_itself_in() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{library_card, now, offered_cards, zone_of},
        play::{cast_card, choose_mode, pass_until, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    for x in [0, 1] {
        let mut s = five_color_setup(&["Green Sun's Zenith", "Llanowar Elves", "Typhoid Rats"]);
        s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
        let zenith = force_new_card_in_hand(&mut s, 0, "Green Sun's Zenith");
        let elves = library_card(&s, 0, "Llanowar Elves");
        let rats = library_card(&s, 0, "Typhoid Rats");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, zenith);
        choose_mode(&mut s, x);
        if x == 1 {
            pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            assert!(!offered_cards(&s).contains(&rats));
            select_card(&mut s, elves);
        }
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), x);
        assert_eq!(zone_of(&s, now(&s, zenith)), Some(ZoneType::Library));
    }
}

/// 2016-06-08 and 2011-06-01 rulings: a countered Zenith goes to the
/// graveyard.
#[test]
fn countered_green_suns_zenith_goes_to_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{now, zone_of},
        play::{cast_card, choose_mode, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Green Sun's Zenith", "Counterspell"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    let zenith = force_new_card_in_hand(&mut s, 0, "Green Sun's Zenith");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, zenith);
    choose_mode(&mut s, 0);
    crate::counter_pending_spell(&mut s, zenith, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, zenith)), Some(ZoneType::Graveyard));
}
