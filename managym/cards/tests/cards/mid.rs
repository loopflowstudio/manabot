//! Tests for cards filed in `src/mid.rs`, in card order.

use crate::support::inspect::zone_of;
use crate::support::{
    game::five_color_setup,
    play::{cast, settle},
};
use managym::state::zone::ZoneType;

#[test]
fn cr_723_3c_croaking_counterpart_prepares_the_original_jump() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{offered_targets, permanent},
        play::{attack_with, cast_card},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            card::Keyword,
            game_object::{ObjectKind, PlayerId, Target},
            mana::Color,
        },
    };

    let mut s =
        five_color_unfunded_setup(&["Croaking Counterpart", "Encouraging Aviator", "Hill Giant"]);
    let aviator = s.force_permanent_on_battlefield(0, "Encouraging Aviator");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "1GU");
    let counterpart = cast(&mut s, "Croaking Counterpart");
    assert!(s.choose_target(Target::Permanent(aviator)));
    settle(&mut s);
    let frog = s
        .battlefield_permanents_named(0, "Encouraging Aviator")
        .into_iter()
        .find(|id| *id != aviator)
        .unwrap();
    let view = s.game().characteristics(frog);
    assert_eq!(
        s.game().state[permanent(&s, frog).object].kind(),
        ObjectKind::Token
    );
    assert_eq!((view.power, view.toughness), (1, 1));
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        [Color::Green]
    );
    assert!(view.has_subtype("Frog") && !view.has_subtype("Bird") && !view.has_subtype("Wizard"));
    s.assert_zone_size(0, ZoneType::Exile, 0);

    clear_summoning_sickness(&mut s, frog);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, frog);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 1);
    let jump = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    let spell = &s.game().state[jump];
    assert_eq!(spell.name, "Jump");
    assert!(spell.types.is_instant());
    assert_eq!(
        spell.colors().into_iter().collect::<Vec<_>>(),
        [Color::Blue]
    );
    assert_eq!((spell.power, spell.toughness), (None, None));
    assert!(!spell.has_subtype("Frog"));

    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, jump);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(giant)
        .keywords
        .has(Keyword::Flying));
    s.assert_zone_size(0, ZoneType::Exile, 0);

    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "3GU");
    cast_card(&mut s, counterpart);
    assert!(!offered_targets(&s).contains(&Target::Permanent(frog)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(zone_of(&s, counterpart), Some(ZoneType::Exile));
}

#[test]
fn consider_surveils_one_then_draws() {
    use crate::support::{
        game::pin_top,
        inspect::hand,
        play::{resolve_top, select_card},
    };

    let mut s = five_color_setup(&["Consider"]);
    let [top, second] = pin_top(&mut s, &["Forest", "Mountain"]).try_into().unwrap();
    cast(&mut s, "Consider");
    resolve_top(&mut s);
    assert!(!hand(&s, 0).contains(&top) && !hand(&s, 0).contains(&second));
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Hand));
}

#[test]
fn join_the_dance_makes_two_humans_and_flashes_back_for_two_more() {
    let mut s = five_color_setup(&["Join the Dance"]);
    let dance = cast(&mut s, "Join the Dance");
    settle(&mut s);
    let humans = s.battlefield_permanents_named(0, "Human Token");
    assert_eq!(humans.len(), 2);
    let view = s.game().characteristics(humans[0]);
    assert_eq!((view.power, view.toughness), (1, 1));
    assert_eq!(zone_of(&s, dance), Some(ZoneType::Graveyard));
    crate::support::play::cast_card(&mut s, dance);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Human Token").len(), 4);
    assert_eq!(zone_of(&s, dance), Some(ZoneType::Exile));
}

/// Cathar Commando pays {1} and itself to destroy an artifact or enchantment,
/// never a creature, and has flash.
#[test]
fn cathar_commando_sacrifices_itself_to_destroy_an_artifact_and_has_flash() {
    use crate::support::play::{casts_at_instant_speed, sacrifices_itself_to_destroy_an_artifact};
    sacrifices_itself_to_destroy_an_artifact("Cathar Commando", "Plains");
    casts_at_instant_speed("Cathar Commando");
}

/// Eaten Alive is cast by sacrificing a creature or by paying {3}{B} more; it
/// exiles its target either way.
#[test]
fn eaten_alive_takes_a_sacrificed_creature_or_three_and_a_black_more() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, force_new_card_in_hand},
        inspect::{card_of, top_spell, zone_of},
        play::{cast_card, choose_mode, select_card, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    for sacrifice in [false, true] {
        let mut s = five_color_unfunded_setup(&["Eaten Alive", "Gray Ogre", "Hill Giant"]);
        force_lands(&mut s, 0, "Swamp", if sacrifice { 1 } else { 5 });
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let giant_card = card_of(&s, giant);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let eaten = force_new_card_in_hand(&mut s, 0, "Eaten Alive");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, eaten);
        // One Swamp cannot pay {3}{B}{B}: the sacrifice is the only way
        // announced, so targeting follows at once.
        if !sacrifice {
            choose_mode(&mut s, 1);
        }
        assert!(s.choose_target(Target::Permanent(giant)));
        if sacrifice {
            select_card(&mut s, ogre_card);
        }
        assert_eq!(top_spell(&s).spent.total(), if sacrifice { 1 } else { 5 });
        settle(&mut s);
        assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Exile));
        assert_eq!(
            zone_of(&s, ogre_card),
            Some(if sacrifice {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

/// Raise the opponent's life by four, then make them lose three.
fn opponent_loses_life(s: &mut crate::support::game::Scenario, loses_life: bool) {
    use crate::support::{
        game::{enters_battlefield_with_triggers, force_new_card_in_hand},
        play::{cast_card, choose_mode, pass_until, stack_departures, target_opponent},
    };
    use managym::agent::action::ActionSpaceKind;
    enters_battlefield_with_triggers(s, 1, "Apothecary Stomper");
    stack_departures(s);
    pass_until(s, ActionSpaceKind::Modal);
    choose_mode(s, 1);
    settle(s);
    if !loses_life {
        s.assert_life(1, 24);
        return;
    }
    let bolt = force_new_card_in_hand(s, 0, "Lightning Bolt");
    cast_card(s, bolt);
    target_opponent(s);
    settle(s);
    s.assert_life(1, 21);
}

#[test]
fn stromkirk_bloodthief_counts_only_after_an_opponent_lost_life() {
    use crate::support::inspect::counters;
    use managym::flow::turn::StepKind;
    for lost in [false, true] {
        let mut s = five_color_setup(&[
            "Stromkirk Bloodthief",
            "Lightning Bolt",
            "Apothecary Stomper",
        ]);
        let thief = s.force_permanent_on_battlefield(0, "Stromkirk Bloodthief");
        opponent_loses_life(&mut s, lost);
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        assert_eq!(counters(&s, thief), i32::from(lost), "lost life: {lost}");
        // The opponent's end step never triggers it.
        s.advance_to_active_step(1, StepKind::End);
        settle(&mut s);
        assert_eq!(counters(&s, thief), i32::from(lost));
    }
}

#[test]
fn bloodtithe_collector_makes_each_opponent_discard_after_a_loss() {
    use crate::support::play::enter_and_settle;
    for lost in [false, true] {
        let mut s = five_color_setup(&[
            "Bloodtithe Collector",
            "Lightning Bolt",
            "Apothecary Stomper",
        ]);
        s.force_card_in_hand(1, "Lightning Bolt");
        opponent_loses_life(&mut s, lost);
        let hand = s.zone_size(1, ZoneType::Hand);
        enter_and_settle(&mut s, "Bloodtithe Collector");
        s.assert_zone_size(1, ZoneType::Hand, hand - usize::from(lost));
    }
}

#[test]
fn slow_lands_count_only_preexisting_lands_you_control() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands},
        inspect::tapped,
        play::play_and_settle,
    };
    for name in [
        "Deserted Beach",
        "Haunted Ridge",
        "Overgrown Farmland",
        "Rockfall Vale",
        "Shipwreck Marsh",
    ] {
        for existing in 0..=2 {
            let mut s = five_color_unfunded_setup(&[name]);
            force_lands(&mut s, 0, "Mountain", existing);
            force_lands(&mut s, 1, "Island", 2);
            play_and_settle(&mut s, name);
            assert_eq!(
                tapped(&s, s.battlefield_permanents_named(0, name)[0]),
                existing < 2
            );
        }
    }
}

#[test]
fn slow_lands_do_not_count_their_simultaneous_entrants() {
    crate::support::cards::slow_lands_ignore_simultaneous_entrants([
        "Deserted Beach",
        "Haunted Ridge",
    ]);
}

#[test]
fn cr_608_2i_search_party_captain_counts_attacker_that_lost_creature_type() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, move_to_hand, until_end_of_turn,
        },
        inspect::{can_cast, top_spell},
        play::{cast_card, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::CardType, effect::Modification},
    };

    let mut s = five_color_unfunded_setup(&["Search Party Captain", "Bear Cub"]);
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let captain = move_to_hand(&mut s, "Search Party Captain");
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, captain));
    clear_summoning_sickness(&mut s, cub);
    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();
    until_end_of_turn(
        &mut s,
        cub,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    s.advance_to_step(StepKind::PostcombatMain);
    assert!(!s.game().characteristics(cub).is_creature());
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, captain));
    cast_card(&mut s, captain);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 3);
}

/// The entry trigger attaches after the Armor resolves, without equipping.
#[test]
fn bramble_armor_attaches_as_it_enters() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, permanent, permanent_of},
        play::{pass_until, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::Target,
    };
    let mut empty = five_color_setup(&["Bramble Armor"]);
    let armor = cast(&mut empty, "Bramble Armor");
    spend_colorless(&mut empty);
    settle(&mut empty);
    let armor = permanent_of(&empty, armor).expect("castable without a creature");
    assert_eq!(permanent(&empty, armor).attached_to, None);

    let mut s = five_color_setup(&["Bramble Armor", "Gray Ogre", "High Fae Trickster"]);
    s.force_permanent_on_battlefield(0, "High Fae Trickster");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::End);
    s.pass_priority();
    s.set_player_mana_pool(0, "1G");
    let armor = cast(&mut s, "Bramble Armor");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let armor = permanent_of(&s, armor).expect("the spell has resolved");
    assert_eq!(permanent(&s, armor).attached_to, None);
    assert!(s.choose_target(Target::Permanent(ogre)));

    let mut removed = s.clone();
    let victim = card_of(&removed, ogre);
    move_card(&mut removed, victim, ZoneType::Hand);
    settle(&mut removed);
    assert_eq!(permanent(&removed, armor).attached_to, None);

    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (4, 3),
        "free, on the opponent's turn"
    );
}

/// Unnatural Growth doubles each of your creatures' power and toughness at the
/// beginning of each combat, and two copies double twice.
#[test]
fn unnatural_growth_doubles_your_creatures_at_the_beginning_of_combat() {
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Unnatural Growth", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Unnatural Growth");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
}

/// Each Unnatural Growth applies independently: two copies take a 2/2 to 4/4
/// and then to 8/8 at the same beginning of combat.
#[test]
fn unnatural_growth_two_copies_double_independently() {
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Unnatural Growth", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Unnatural Growth");
    s.force_permanent_on_battlefield(0, "Unnatural Growth");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (8, 8));
}

/// Adeline's power counts every creature its controller has, itself included;
/// "whenever you attack" fires for another attacker and makes a tapped, attacking Human.
#[test]
fn adeline_attack_trigger_makes_an_attacking_human_and_power_counts_creatures() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::tapped,
        play::{attack_with, pass_until, resolve_top},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["Adeline, Resplendent Cathar", "Bear Cub"]);
    let adeline = s.force_permanent_on_battlefield(0, "Adeline, Resplendent Cathar");
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    assert_eq!(s.game().characteristics(adeline).power, 2);
    clear_summoning_sickness(&mut s, cub);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, cub);
    resolve_top(&mut s);
    let humans = s.battlefield_permanents_named(0, "Human Token");
    assert_eq!(humans.len(), 1);
    assert!(tapped(&s, humans[0]));
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .defender(humans[0])
        .is_some());
    assert_eq!(s.game().characteristics(adeline).power, 3);
}

/// Drive an Adeline attack trigger to the token's attack-target choice with
/// Adeline attacking `at_walker` or the player, and a planeswalker opposite.
fn adeline_token_defender(
    at_walker: bool,
    token_at_walker: bool,
) -> (
    managym::state::game_object::AttackTarget,
    managym::state::game_object::AttackTarget,
) {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, set_counters},
        inspect::offered_targets,
        play::choose,
    };
    use managym::{
        agent::action::Action,
        flow::{combat::AttackTarget, turn::StepKind},
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };

    let mut s = five_color_unfunded_setup(&["Adeline, Resplendent Cathar", "Ajani Resolute"]);
    let adeline = s.force_permanent_on_battlefield(0, "Adeline, Resplendent Cathar");
    let walker = s.force_permanent_on_battlefield(1, "Ajani Resolute");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker_object = s.game().permanent_object(walker).unwrap();
    clear_summoning_sickness(&mut s, adeline);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(&mut s, |a| {
        matches!(a, Action::DeclareAttacker { permanent, attack: Some(t), .. }
            if *permanent == adeline
                && matches!(t, AttackTarget::Permanent(o) if *o == walker_object) == at_walker)
    });
    for _ in 0..4 {
        if !offered_targets(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Player(PlayerId(1))));
    assert!(offered.contains(&Target::Permanent(walker)));
    let pick = if token_at_walker {
        Target::Permanent(walker)
    } else {
        Target::Player(PlayerId(1))
    };
    assert!(s.choose_target(pick));
    crate::support::play::settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Human Token")[0];
    let combat = s.game().state.combat.as_ref().unwrap();
    (
        combat.defender(adeline).unwrap(),
        combat.defender(token).unwrap(),
    )
}

/// Adeline attacking alone triggers (CR 508.1m "whenever you attack"), and the
/// token's controller picks its defender independently of the attacker's:
/// here the player while Adeline attacks the planeswalker.
#[test]
fn adeline_token_picks_its_own_attack_target_apart_from_the_attacker() {
    use managym::flow::combat::AttackTarget;
    let (adeline, token) = adeline_token_defender(true, false);
    assert!(matches!(adeline, AttackTarget::Permanent(_)));
    assert!(matches!(token, AttackTarget::Player(_)));
}

/// The token is created for each opponent, not only the one Adeline attacked,
/// and may attack that opponent's planeswalker.
#[test]
fn adeline_token_may_attack_a_planeswalker_while_adeline_attacks_the_player() {
    use managym::flow::combat::AttackTarget;
    let (adeline, token) = adeline_token_defender(false, true);
    assert!(matches!(adeline, AttackTarget::Player(_)));
    assert!(matches!(token, AttackTarget::Permanent(_)));
}
