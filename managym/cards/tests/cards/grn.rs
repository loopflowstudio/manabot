//! Tests for cards filed in `src/grn.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::{card_of, hand},
    play::{cast, settle},
};
use managym::state::{game_object::PlayerId, player::ManaPayment};

/// Midnight Reaper triggers for each nontoken creature its controller
/// controlled that died, itself and a land copying a creature included, and not
/// for a creature token dying beside them.
#[test]
fn midnight_reaper_pings_and_draws_for_each_nontoken_death() {
    let mut s = five_color_setup(&["Midnight Reaper", "Gray Ogre", "Fumigate"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Midnight Reaper");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    // A noncreature card copying a creature is a nontoken creature.
    let island = s.force_permanent_on_battlefield(0, "Island");
    let original = s.game().state[card_of(&s, ogre)].clone();
    let copy = card_of(&s, island);
    s.game_mut().state[copy].become_copy_of(&original, &[]);
    s.game_mut()
        .create_token("token.cat_1_1_w", PlayerId(0))
        .unwrap();
    let before = hand(&s, 0).len();
    cast(&mut s, "Fumigate");
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 3,
        "three Reaper triggers".into(),
    );
    settle(&mut s);
    // Fumigate gains one for each of four creatures; each trigger deals one.
    s.assert_life(0, 21);
    assert_eq!(hand(&s, 0).len(), before + 3);
}

#[test]
fn printed_creature_swiftblade_vindicator() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat(
        "Swiftblade Vindicator",
        1,
        1,
        &[Keyword::Vigilance, Keyword::Trample, Keyword::DoubleStrike],
    );
}

#[test]
fn swiftblade_vindicator_tramples_after_its_blocker_dies_in_first_strike() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = five_color_setup(&["Swiftblade Vindicator", "Healer's Hawk"]);
    let swiftblade = s.force_permanent_on_battlefield(0, "Swiftblade Vindicator");
    s.force_permanent_on_battlefield(1, "Healer's Hawk");
    clear_summoning_sickness(&mut s, swiftblade);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, swiftblade);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 19);
}

/// "When this creature enters, each opponent discards a card": the opponent
/// chooses among only their own cards, without a target, and the
/// controller's hand is untouched.
#[test]
fn foundations_5f_burglar_rat() {
    use crate::support::{
        game::{five_color_setup, move_card, put_onto_battlefield},
        inspect::{hand, library_card, offered_cards, zone_of},
        play::{fork_selecting, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Burglar Rat"]);
    let theirs: Vec<_> = ["Plains", "Island"]
        .into_iter()
        .map(|name| {
            let id = library_card(&s, 1, name);
            move_card(&mut s, id, ZoneType::Hand)
        })
        .collect();
    let id = library_card(&s, 0, "Forest");
    let ours = move_card(&mut s, id, ZoneType::Hand);
    put_onto_battlefield(&mut s, 0, "Burglar Rat");
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut wanted = theirs.clone();
    wanted.sort();
    assert_eq!(offered, wanted);
    for discarded in theirs {
        let mut fork = fork_selecting(&s, discarded);
        settle(&mut fork);
        assert_eq!(zone_of(&fork, discarded), Some(ZoneType::Graveyard));
        assert_eq!(hand(&fork, 1).len(), 1);
        assert_eq!(hand(&fork, 0), vec![ours]);
    }
}

/// "Search your library for up to two basic land cards and/or Gate cards,
/// put them onto the battlefield tapped, then shuffle": basics and a Gate are
/// offered, a creature never; the chosen lands enter tapped.
#[test]
fn foundations_5f_circuitous_route() {
    use crate::support::{
        game::five_color_setup,
        inspect::{offered_cards, permanent_of, tapped},
        play::{cast, fork_selecting, pass_until, select_card, settle, spend_colorless},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Circuitous Route", "Gray Ogre", "Azorius Guildgate"]);
    cast(&mut s, "Circuitous Route");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    let name = |s: &crate::support::game::Scenario, id: managym::state::game_object::ObjectId| {
        s.game().state[id].name.clone()
    };
    assert!(offered
        .iter()
        .any(|id| name(&s, *id) == "Azorius Guildgate"));
    assert!(offered.iter().any(|id| name(&s, *id) == "Forest"));
    assert!(offered.iter().all(|id| name(&s, *id) != "Gray Ogre"));
    let gate = *offered
        .iter()
        .find(|id| name(&s, **id) == "Azorius Guildgate")
        .unwrap();
    let forest = *offered
        .iter()
        .find(|id| name(&s, **id) == "Forest")
        .unwrap();
    let mut none = s.clone();
    settle(&mut none);
    assert_eq!(none.battlefield_permanents_named(0, "Forest").len(), 0);

    select_card(&mut s, gate);
    let _ = fork_selecting;
    select_card(&mut s, forest);
    settle(&mut s);
    for card in [gate, forest] {
        let permanent = permanent_of(&s, card).expect("on the battlefield");
        assert!(tapped(&s, permanent));
    }
}

#[test]
fn foundations_stack_copy_storm_counts_only_earlier_matching_casts() {
    use crate::support::{
        game::{move_card, move_to_hand},
        inspect::{now, offered_targets},
        play::{cast_card, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, zone::ZoneType},
    };

    for (prior, counter_original) in [(0, false), (1, false), (3, true), (8, true)] {
        let mut s = five_color_setup(&[
            "Thousand-Year Storm",
            "Giant Growth",
            "Lightning Bolt",
            "Gray Ogre",
            "Counterspell",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
        let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
        let growth = move_to_hand(&mut s, "Giant Growth");
        for _ in 0..prior {
            s.set_player_mana_pool(0, "G");
            let appearance = move_card(&mut s, growth, ZoneType::Hand);
            cast_card(&mut s, appearance);
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(&mut s);
        }
        s.set_player_mana_pool(0, "10UURRR");
        let storm = s.force_permanent_on_battlefield(0, "Thousand-Year Storm");
        let spirits: Vec<_> = (0..16)
            .map(|_| {
                s.game_mut()
                    .create_token("token.spirit", PlayerId(1))
                    .unwrap()
            })
            .collect();
        let bolt = cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        if counter_original {
            // A later instant by the same caster does not contribute. Removing
            // Storm first leaves just the original Storm trigger on the stack.
            let source = s.game().permanent_object(storm).unwrap();
            s.game_mut().move_object(source, ZoneType::Graveyard);
            cast(&mut s, "Counterspell");
            assert!(s.choose_target(Target::StackSpell(now(&s, bolt))));
            resolve_top(&mut s);
        }
        resolve_top(&mut s);
        let mut fork = s.clone();
        for state in [&mut s, &mut fork] {
            for spirit in spirits.iter().take(prior) {
                assert_eq!(state.action_space().kind, ActionSpaceKind::ChooseTarget);
                assert!(spirits
                    .iter()
                    .all(|id| offered_targets(state).contains(&Target::Permanent(*id))));
                assert!(state.choose_target(Target::Permanent(*spirit)));
            }
            assert_eq!(
                state.game().state.stack_objects.len(),
                prior + usize::from(!counter_original)
            );
            settle(state);
            assert_eq!(state.life(1), if counter_original { 20 } else { 17 });
            assert_eq!(
                state.battlefield_permanents_named(1, "Spirit Token").len(),
                16 - prior
            );
            assert_eq!(
                state.game().state.turn.casts.this_turn[0].len(),
                prior + 2 + usize::from(counter_original)
            );
        }
        assert_eq!(
            s.game().state.deterministic_hash(),
            fork.game().state.deterministic_hash()
        );
    }
}

#[test]
fn affectionate_indrik_fights_only_when_accepted_and_both_creatures_remain() {
    use crate::support::{
        game::move_card,
        inspect::{now, offered_cards, permanent, zone_of},
        play::{choose, enter_until_target, resolve_top, select_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Affectionate Indrik", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let indrik = enter_until_target(&mut s, "Affectionate Indrik");
    assert!(s.choose_target(Target::Permanent(wurm)));
    let root = s.snapshot();
    for (accept, source_gone, target_gone) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, false, true),
    ] {
        s.restore(&root);
        if source_gone {
            let current = now(&s, indrik);
            move_card(&mut s, current, ZoneType::Hand);
        }
        if target_gone {
            let current = crate::support::inspect::card_of(&s, wurm);
            move_card(&mut s, current, ZoneType::Hand);
        }
        resolve_top(&mut s);
        if source_gone || target_gone {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        } else {
            assert_eq!(
                offered_cards(&s),
                [now(&s, indrik)],
                "{:?}",
                s.action_space().actions
            );
            if accept {
                select_card(&mut s, indrik);
            } else {
                choose(&mut s, |action| matches!(action, Action::Decline { .. }));
            }
        }
        settle(&mut s);
        if accept && !source_gone && !target_gone {
            assert_eq!(zone_of(&s, indrik), Some(ZoneType::Graveyard));
            assert!(s.game().state.permanents[wurm].is_none());
        } else {
            if !target_gone {
                assert_eq!(permanent(&s, wurm).damage, 0);
            }
            assert_eq!(
                zone_of(&s, indrik),
                Some(if source_gone {
                    ZoneType::Hand
                } else {
                    ZoneType::Battlefield
                })
            );
        }
    }
}

/// Cast a Lightning Bolt from `player`'s hand at the other player, keeping
/// every copy on that target, and return how many copies dealt damage.
fn storm_bolt(s: &mut crate::support::game::Scenario, player: usize) -> i32 {
    use crate::support::{
        game::move_card,
        inspect::{find_owned_card_off_battlefield, zone_of},
        play::{cast_card, choose},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, zone::ZoneType},
    };

    let other = 1 - player;
    let mut bolt = find_owned_card_off_battlefield(s, player, "Lightning Bolt");
    if zone_of(s, bolt) != Some(ZoneType::Hand) {
        bolt = move_card(s, bolt, ZoneType::Hand);
    }
    s.set_player_mana_pool(player, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..10 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.action_space().player == Some(PlayerId(player))
        {
            break;
        }
        s.pass_priority();
    }
    let life = s.life(other);
    cast_card(s, bolt);
    for _ in 0..100 {
        let space = s.action_space();
        match space.kind {
            // A copy's new-target choice offers only other targets beside
            // keeping the current one.
            ActionSpaceKind::ChooseTarget => {
                let keep = |a: &Action| matches!(a, Action::ChooseTarget { target: Target::Player(p), .. } if p.0 == other);
                if space.actions.iter().any(keep) {
                    choose(s, keep)
                } else {
                    choose(s, |a| matches!(a, Action::Decline { .. }))
                }
            }
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => {
                return (life - s.life(other)) / 3 - 1;
            }
            _ => {
                let index = space
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::PassPriority { .. }))
                    .unwrap_or(0);
                s.step_action(index);
            }
        }
    }
    panic!("the bolt did not resolve")
}

fn storm_setup() -> crate::support::game::Scenario {
    let mut s = five_color_setup(&[
        "Thousand-Year Storm",
        "Lightning Bolt",
        "Agent of Treachery",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    for player in 0..2 {
        s.game_mut().state.players[player].life = 100;
    }
    s
}

/// Instants cast before Storm arrived count, whether they resolved before it
/// was cast or were cast in response to it (XMage `test_CalcBeforeStorm`,
/// `test_CalcStackBefore`, `test_CalcStackAfter`).
#[test]
fn thousand_year_storm_counts_casts_from_before_it_arrived() {
    for respond in [false, true] {
        let mut s = storm_setup();
        if !respond {
            assert_eq!(storm_bolt(&mut s, 0), 0, "no Storm, no copies");
        }
        s.set_player_mana_pool(0, "4UR");
        cast(&mut s, "Thousand-Year Storm");
        if respond {
            assert_eq!(storm_bolt(&mut s, 0), 0);
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Thousand-Year Storm")
                .len(),
            1
        );
        assert_eq!(storm_bolt(&mut s, 0), 1, "respond={respond}");
    }
}

/// Copies grow with each instant its controller casts this turn, across steps,
/// and the count restarts on the next turn (XMage `test_CalcAfterStormOnSameStep`,
/// `test_CalcAfterStormOnDiffStep`, `test_OwnCounts`).
#[test]
fn thousand_year_storm_counts_grow_across_steps_and_reset_each_turn() {
    use managym::flow::turn::StepKind;

    let mut s = storm_setup();
    assert_eq!(storm_bolt(&mut s, 0), 0);
    s.force_permanent_on_battlefield(0, "Thousand-Year Storm");
    assert_eq!(storm_bolt(&mut s, 0), 1);
    assert_eq!(storm_bolt(&mut s, 0), 2);
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert_eq!(storm_bolt(&mut s, 0), 3);
    s.advance_to_step(StepKind::PostcombatMain);
    assert_eq!(storm_bolt(&mut s, 0), 4);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(storm_bolt(&mut s, 0), 0);
    assert_eq!(storm_bolt(&mut s, 0), 1);
    s.advance_to_step(StepKind::PostcombatMain);
    assert_eq!(storm_bolt(&mut s, 0), 2);
}

/// Opponents' spells neither trigger Storm nor count, and after a control
/// change it counts only its new controller's spells (XMage
/// `test_OpponentDontCounts`, `test_GetControlNotCounts`; Agent of Treachery
/// stands in for Lay Claim).
#[test]
fn thousand_year_storm_counts_only_its_controllers_spells() {
    use crate::support::{
        game::move_from_library,
        inspect::permanent,
        play::{cast_card, pass_until},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = storm_setup();
    let storm = s.force_permanent_on_battlefield(0, "Thousand-Year Storm");
    assert_eq!(storm_bolt(&mut s, 0), 0);
    assert_eq!(storm_bolt(&mut s, 1), 0);
    assert_eq!(storm_bolt(&mut s, 0), 1);
    assert_eq!(storm_bolt(&mut s, 1), 0);

    let agent = move_from_library(&mut s, 1, "Agent of Treachery", ZoneType::Hand);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "5UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, agent);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(storm)));
    settle(&mut s);
    assert_eq!(permanent(&s, storm).controller, PlayerId(1));
    // Player 0's earlier instants this turn neither count for nor trigger it.
    assert_eq!(storm_bolt(&mut s, 0), 0);
    assert_eq!(storm_bolt(&mut s, 0), 0);
    assert_eq!(storm_bolt(&mut s, 1), 0);
    assert_eq!(storm_bolt(&mut s, 1), 1);
}

/// Healer's Hawk is a 1/1 flying lifelinker that connects and gains life.
#[test]
fn healers_hawk_connects_in_the_air_and_gains_life() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Healer's Hawk", 1, 1, &[Keyword::Flying, Keyword::Lifelink]);
}

#[test]
fn thousand_year_storm_counts_countered_casts_and_copies_a_targetless_spell() {
    use crate::support::{
        game::move_from_library,
        inspect::{hand, top_spell, zone_of},
        play::{cast_card, resolve_top},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Thousand-Year Storm", "Divination", "Counterspell"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let first = cast(&mut s, "Divination");
    let first_stack = top_spell(&s).object;
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(first_stack)));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard));
    s.force_permanent_on_battlefield(0, "Thousand-Year Storm");
    let second = cast(&mut s, "Divination");
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Stack));
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 4);
}

#[test]
fn murmuring_mystic_makes_a_bird_illusion_for_each_instant_or_sorcery_cast() {
    use crate::support::play::{cast_owned, settle, spend_colorless};
    let mut s = five_color_setup(&["Murmuring Mystic", "Deduce"]);
    s.force_permanent_on_battlefield(0, "Murmuring Mystic");
    cast_owned(&mut s, "Deduce");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Bird Illusion Token")
            .len(),
        1
    );
}
