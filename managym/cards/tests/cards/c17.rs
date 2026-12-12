//! Tests for cards filed in `src/c17.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, force_new_card_in_hand, move_card, protection,
        set_counters, Scenario,
    },
    inspect::{card_of, zone_of},
    play::{
        attack_with, attack_with_group, cast, cast_card, offers_ability, pass_until, settle,
        spend_colorless,
    },
};
use managym::state::ability::DamageKind;
use managym::state::card::SourceQuality;
use managym::{
    agent::{action::Action, action::ActionSpaceKind, observation::Observation},
    flow::turn::StepKind,
    state::{
        effect::{Affected, EffectDuration, Modification},
        game_object::{PlayerId, Target},
        mana::Color,
        permanent::CounterKind,
        zone::ZoneType,
    },
};

fn offered_targets(s: &Scenario) -> Vec<Target> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseTarget { target, .. } => Some(*target),
            _ => None,
        })
        .collect()
}

fn tokens(s: &Scenario, player: usize) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(player))
        .iter()
        .filter(|object| !s.game().state[**object].is_card())
        .count()
}

/// The caster's permanents phase out and the spell exiles itself. While they
/// are out, they keep their observation rows but nothing can target them,
/// Pyroclasm misses them, and neither Lightning Bolt nor an attack can reach
/// the caster. They phase in on the caster's next untap step, before it
/// untaps, with their counters, and with no enters trigger (Bastion of
/// Remembrance makes no Soldier).
#[test]
fn teferis_protection_phases_out_the_casters_permanents_until_their_untap_step() {
    let mut s = five_color_setup(&[
        "Teferi's Protection",
        "Gray Ogre",
        "Hill Giant",
        "Bastion of Remembrance",
        "Llanowar Elves",
        "Pyroclasm",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let bastion = s.force_permanent_on_battlefield(0, "Bastion of Remembrance");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let soldier = s
        .game_mut()
        .create_token("token.soldier", PlayerId(0))
        .unwrap();
    let soldiers = tokens(&s, 0);
    let rows = Observation::for_player(s.game(), PlayerId(1))
        .opponent_permanents
        .len();
    let seen = [ogre, bastion, elves, soldier].map(|id| card_of(&s, id));

    let protection = cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    assert_eq!(zone_of(&s, protection), Some(ZoneType::Exile));
    assert!(s.game().is_phased_out(ogre));
    assert!(s.game().is_phased_out(bastion));
    assert!(s.game().is_phased_out(soldier));
    assert_eq!(
        Observation::for_player(s.game(), PlayerId(1))
            .opponent_permanents
            .len(),
        rows,
        "phased-out permanents keep their public rows"
    );

    cast(&mut s, "Lightning Bolt");
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(ogre)));
    assert!(
        !targets.contains(&Target::Player(PlayerId(0))),
        "protection from everything stops even the caster's own spell"
    );
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);

    s.advance_to_active_step(1, StepKind::Main);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    s.set_player_mana_pool(1, "RR");
    let pyroclasm = force_new_card_in_hand(&mut s, 1, "Pyroclasm");
    cast_card(&mut s, pyroclasm);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 0);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, giant);
    s.advance_to_active_step(1, StepKind::End);
    assert_eq!(s.life(0), 20, "the attack's damage is prevented");
    assert!(
        s.game().is_phased_out(ogre),
        "still out on the opponent's turn"
    );

    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!s.game().is_phased_out(ogre));
    assert!(!s.game().is_phased_out(bastion));
    assert!(!s.game().is_phased_out(soldier));
    assert!(!s.game().is_phased_out(elves));
    assert!(!s.game().state.events.iter().any(|event| matches!(
        event,
        managym::flow::event::GameEvent::CardMoved { departed: Some(object), .. } if seen.contains(object)
    )));
    let permanent = s.game().state.permanents[ogre].as_ref().unwrap();
    assert!(!permanent.tapped, "it phased in before the untap");
    assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 1);
    assert_eq!(tokens(&s, 0), soldiers, "phasing in is no zone change");
    assert_eq!(s.game().player_effects(PlayerId(0)).count(), 0);
    s.allow_priority_floats();
    crate::support::play::tap_for_mana(&mut s, elves);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
}

#[test]
fn teferis_protection_does_not_stop_nontargeted_discard() {
    use crate::support::game::force_new_card_in_hand;

    let mut s = five_color_setup(&["Teferi's Protection", "Kefka, Court Mage", "Gray Ogre"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    let discard = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Hand));
    s.advance_to_active_step(1, StepKind::Main);
    let kefka = force_new_card_in_hand(&mut s, 1, "Kefka, Court Mage");
    s.set_player_mana_pool(1, "2UBR");
    cast_card(&mut s, kefka);
    settle(&mut s);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
}

#[test]
fn teferis_protection_rechecks_pending_spell_targets() {
    use crate::support::{
        game::move_from_library,
        inspect::{now, permanent},
        play::choose,
    };
    use managym::flow::event::GameEvent;

    for two_targets in [false, true] {
        let mut s = five_color_setup(&[
            "Teferi's Protection",
            "Gray Ogre",
            "Lightning Bolt",
            "Arc Trail",
        ]);
        let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let protection = move_from_library(&mut s, 0, "Teferi's Protection", ZoneType::Hand);
        let name = if two_targets {
            "Arc Trail"
        } else {
            "Lightning Bolt"
        };
        let spell = move_from_library(&mut s, 1, name, ZoneType::Hand);
        s.advance_to_active_step(1, StepKind::Main);
        s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
        s.set_player_mana_pool(1, "1R");
        s.set_player_mana_pool(0, "2W");
        cast_card(&mut s, spell);
        assert!(s.choose_target(if two_targets {
            Target::Permanent(mine)
        } else {
            Target::Player(PlayerId(0))
        }));
        if two_targets {
            assert!(s.choose_target(Target::Permanent(theirs)));
        }
        let stacked = now(&s, spell);
        s.pass_priority();
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == protection),
        );
        settle(&mut s);
        assert!(s.game().is_phased_out(mine));
        assert_eq!(permanent(&s, mine).damage, 0);
        assert_eq!(
            permanent(&s, theirs).damage,
            if two_targets { 1 } else { 0 }
        );
        assert_eq!(
            s.game().state.events.iter().any(|event| matches!(
                event, GameEvent::SpellResolved { object_id } if *object_id == stacked
            )),
            two_targets
        );
        s.assert_life(0, 20);
    }
}

/// While the caster's life total can't change, a life payment is refused;
/// the record alone lets damage be dealt without moving the total, and it
/// ends as the caster's next turn begins.
#[test]
fn teferis_protection_locks_the_casters_life_total_until_their_next_turn() {
    let mut s = five_color_setup(&["Teferi's Protection", "Prismatic Vista"]);
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    let vista = s.force_permanent_on_battlefield(0, "Prismatic Vista");
    assert!(!offers_ability(&mut s, vista, 0), "no life can be paid");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s.game().life_total_cant_change(PlayerId(0)));
    assert!(offers_ability(&mut s, vista, 0));

    let mut s = five_color_setup(&["Lightning Bolt"]);
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Player(PlayerId(0))],
        Modification::LifeTotalCantChange,
        EffectDuration::UntilYourNextTurn,
    );
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!(s.life(0), 20);
}

/// CR 506.4, 509.1h, 702.26b: phasing out a declared blocker removes it from
/// combat (`blocking == None`) while its attacker remains `blocked`. An
/// attacker without trample deals no unblocked damage; one with trample assigns
/// its full combat damage to the defending player.
#[test]
fn phased_out_blocker_leaves_combat_while_attacker_stays_blocked() {
    use managym::state::card::{Keyword, Keywords};

    for with_trample in [false, true] {
        let mut s = five_color_setup(&["Hill Giant", "Gray Ogre"]);
        let attacker = s.force_permanent_on_battlefield(0, "Hill Giant");
        clear_summoning_sickness(&mut s, attacker);
        if with_trample {
            let target = s.game().affected_permanent(attacker).unwrap();
            s.game_mut().apply_continuous(
                None,
                PlayerId(0),
                [target],
                Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                EffectDuration::EndOfTurn,
            );
        }
        let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        let block_index = s
            .action_space()
            .actions
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::DeclareBlocker {
                        blocker: b,
                        attacker: Some(at),
                        ..
                    } if *b == blocker && *at == attacker
                )
            })
            .expect("block offer");
        s.step_action(block_index);
        pass_until(&mut s, ActionSpaceKind::Priority);

        s.game_mut().phase_out([blocker]);

        let view = Observation::for_player(s.game(), PlayerId(0));
        let attacker_row = view
            .agent_permanents
            .iter()
            .find(|p| p.id == s.game().state.permanents[attacker].as_ref().unwrap().id.0 as i32)
            .expect("attacker row");
        let blocker_row = view
            .opponent_permanents
            .iter()
            .find(|p| p.id == s.game().state.permanents[blocker].as_ref().unwrap().id.0 as i32)
            .expect("blocker row");
        assert!(attacker_row.blocked, "attacker remains blocked");
        assert_eq!(
            blocker_row.blocking, None,
            "phased-out blocker leaves combat"
        );

        s.advance_to_active_step(0, StepKind::End);
        assert_eq!(
            s.life(1),
            if with_trample { 17 } else { 20 },
            "with_trample={with_trample}"
        );
    }
}

/// Ramos counts the colors of each spell its controller casts, reading a
/// countered spell as it last existed on the stack, which both seats see on
/// the pending trigger. Removing five counters adds two mana of each color,
/// once each turn.
#[test]
fn ramos_counts_spell_colors_even_when_countered_and_pays_ten_mana_once_a_turn() {
    use crate::support::{
        game::set_counters,
        inspect::{counters_of, stack_spell_card},
        play::activate,
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment};
    let mut s = five_color_setup(&[
        "Ramos, Dragon Engine",
        "Lightning Bolt",
        "Foggy Swamp Spirit Keeper",
        "Sol Ring",
        "Counterspell",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ramos = s.force_permanent_on_battlefield(0, "Ramos, Dragon Engine");
    let counters = |s: &Scenario| counters_of(s, ramos, CounterKind::PlusOnePlusOne);
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    cast_card(&mut s, ring);
    settle(&mut s);
    assert_eq!(counters(&s), 0);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // A cast trigger names its triggering object a spell, not a permanent.
    let text: Vec<String> = Observation::for_player(s.game(), PlayerId(1))
        .stack_objects
        .into_iter()
        .filter_map(|object| object.description)
        .collect();
    assert!(
        text.iter()
            .any(|text| text.contains("number of colors of that spell +1/+1 counters")),
        "{text:?}"
    );
    assert!(
        text.iter().all(|text| !text.contains("that permanent")),
        "{text:?}"
    );
    settle(&mut s);
    assert_eq!(counters(&s), 1);
    let keeper = force_new_card_in_hand(&mut s, 0, "Foggy Swamp Spirit Keeper");
    cast_card(&mut s, keeper);
    let keeper = stack_spell_card(&s, "Foggy Swamp Spirit Keeper");
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(keeper)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, keeper), Some(ZoneType::Graveyard), "countered");
    let projected = [PlayerId(0), PlayerId(1)].map(|viewer| {
        Observation::for_player(s.game(), viewer)
            .continuation
            .into_iter()
            .find(|frame| frame.kind == 3)
            .expect("Ramos's trigger")
            .effect_execution
    });
    assert!(!projected[0].is_empty());
    assert_eq!(projected[0], projected[1]);
    settle(&mut s);
    assert_eq!(counters(&s), 3);

    s.set_player_mana_pool(0, "");
    s.allow_priority_floats();
    set_counters(&mut s, ramos, CounterKind::PlusOnePlusOne, 4);
    assert!(!offers_ability(&mut s, ramos, 0), "five counters to remove");
    set_counters(&mut s, ramos, CounterKind::PlusOnePlusOne, 6);
    activate(&mut s, ramos, 0);
    // Its one output: a decision with a single choice, which play skips.
    crate::support::play::choose_mode(&mut s, 0);
    assert_eq!(counters(&s), 1);
    let pool = s.game().state.players[0].mana_pool.mana().clone();
    assert_eq!(pool.mana, [2, 2, 2, 2, 2, 0]);
    set_counters(&mut s, ramos, CounterKind::PlusOnePlusOne, 5);
    assert!(!offers_ability(&mut s, ramos, 0), "once each turn");
}

#[test]
fn ramos_counts_colors_only_after_the_spell_is_paid_for() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{counters, top_spell},
        play::{resolve_top, spend_colorless, spend_named},
    };
    use managym::state::stack_object::StackObject;

    let mut s =
        five_color_unfunded_setup(&["Ramos, Dragon Engine", "Twinflame Tyrant", "Sol Ring"]);
    let ramos = s.force_permanent_on_battlefield(0, "Ramos, Dragon Engine");
    set_counters(&mut s, ramos, CounterKind::PlusOnePlusOne, 4);
    let caster = PlayerId(0);
    let tyrant = move_to_hand(&mut s, "Twinflame Tyrant");
    s.set_player_mana_pool(0, "2RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_cast(&s, tyrant));
    assert!(!offers_ability(&mut s, ramos, 0));

    s.set_player_mana_pool(0, "3RRU");
    cast_card(&mut s, tyrant);
    assert!(s.game().state.turn.casts.this_turn[caster.0].is_empty());
    assert_eq!(counters(&s, ramos), 4);
    assert!(s
        .game()
        .state
        .stack_objects
        .iter()
        .all(|entry| matches!(entry, StackObject::Spell(_))));
    spend_named(&mut s, |label| label == "Spend {U} (expires at step end)");
    spend_colorless(&mut s);
    assert!(top_spell(&s)
        .spent
        .mana()
        .iter()
        .any(|unit| unit.color == managym::state::mana::Color::Blue as u8));
    assert_eq!(counters(&s, ramos), 4);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(
        counters(&s, ramos),
        5,
        "a spell with two red pips is still one color"
    );
    assert_eq!(
        top_spell(&s).object,
        crate::support::inspect::now(&s, tyrant)
    );
    settle(&mut s);

    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Sol Ring");
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "colorless still triggers"
    );
    resolve_top(&mut s);
    assert_eq!(counters(&s, ramos), 5);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn teferis_protection_competes_with_damage_doubling_after_exiling_itself() {
    use crate::support::{
        inspect::{mode_labels, top_spell},
        play::{choose_mode, spend_colorless},
    };

    let mut s = five_color_setup(&["Teferi's Protection", "Twinflame Tyrant", "Aardvark Sloth"]);
    cast(&mut s, "Teferi's Protection");
    spend_colorless(&mut s);
    let spell = top_spell(&s).object;
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
    let protection = s
        .game()
        .player_effects(PlayerId(0))
        .find(|effect| effect.modification == protection(SourceQuality::Everything))
        .unwrap();
    assert_eq!(protection.source_object, Some(spell));

    let sloth = s.force_permanent_on_battlefield(1, "Aardvark Sloth");
    s.force_permanent_on_battlefield(1, "Twinflame Tyrant");
    clear_summoning_sickness(&mut s, sloth);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, sloth);
    pass_until(&mut s, ActionSpaceKind::Modal);

    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2);
    for label in [
        "Teferi's Protection: Prevent all damage",
        "Twinflame Tyrant: Double the damage",
    ] {
        let mut branch = s.clone();
        choose_mode(
            &mut branch,
            labels.iter().position(|offer| offer == label).unwrap(),
        );
        branch.advance_to_step(StepKind::EndOfCombat);
        branch.assert_life(0, 20);
        branch.assert_life(1, 20);
    }
}

#[test]
fn teferis_protection_locks_life_without_preventing_unpreventable_combat_damage() {
    use crate::support::play::enter_and_settle;
    use managym::flow::event::GameEvent;

    let mut s = five_color_setup(&[
        "Teferi's Protection",
        "Inspiring Overseer",
        "Aardvark Sloth",
    ]);
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    // Return an Overseer from the library so only its trigger alters the hand.
    enter_and_settle(&mut s, "Inspiring Overseer");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    s.assert_life(0, 20);
    // Remove the blocker so the lifelinker can hit the protected player.
    let overseer = s.battlefield_permanents_named(0, "Inspiring Overseer")[0];
    let object = card_of(&s, overseer);
    crate::support::game::move_card(&mut s, object, ZoneType::Graveyard);

    s.advance_to_active_step(1, StepKind::Main);
    let sloth = s.force_permanent_on_battlefield(1, "Aardvark Sloth");
    clear_summoning_sickness(&mut s, sloth);
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [Affected::Player(PlayerId(1))],
        Modification::DamageCantBePrevented(DamageKind::Any),
        EffectDuration::EndOfTurn,
    );
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, sloth);
    s.advance_to_active_step(1, StepKind::EndOfCombat);
    s.assert_life(0, 20);
    s.assert_life(1, 23);
    assert!(s
        .game()
        .state
        .events
        .iter()
        .any(|event| matches!(event, GameEvent::DamageDealt { amount: 3, .. })));
}

#[test]
fn teferis_protection_phases_out_banishing_light_without_returning_its_card() {
    let mut s = five_color_setup(&[
        "Teferi's Protection",
        "Banishing Light",
        "Gray Ogre",
        "Disenchant",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = card_of(&s, ogre);
    let light = cast(&mut s, "Banishing Light");
    crate::support::play::spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));

    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let light = crate::support::inspect::permanent_of(&s, light).unwrap();
    assert!(!s.game().is_phased_out(light));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(light)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
}

#[test]
fn teferis_protection_preserves_entry_choices_and_suspends_static_and_triggered_abilities() {
    use crate::support::{
        inspect::permanent_of,
        play::{choose_entry_value, enter_and_settle, resolve_top, spend_colorless},
    };

    let mut s = five_color_setup(&[
        "Teferi's Protection",
        "Adaptive Automaton",
        "Llanowar Elves",
        "Koma, Cosmos Serpent",
    ]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let automaton = cast(&mut s, "Adaptive Automaton");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    let automaton = permanent_of(&s, automaton).unwrap();
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Koma, Cosmos Serpent");

    let ours = enter_and_settle(&mut s, "Llanowar Elves");
    let ours = permanent_of(&s, ours).unwrap();
    assert_eq!(s.game().characteristics(ours).power, 2);
    assert_eq!(s.game().characteristics(elves).power, 1);

    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    let newcomer = enter_and_settle(&mut s, "Llanowar Elves");
    let newcomer = permanent_of(&s, newcomer).unwrap();
    assert_eq!(
        s.game().characteristics(newcomer).power,
        1,
        "the phased-out lord grants nothing"
    );
    s.advance_to_active_step(1, StepKind::Draw);
    assert_eq!(tokens(&s, 0), 0, "the phased-out Koma misses upkeep");
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!s.game().is_phased_out(automaton));
    assert_eq!(
        s.game().characteristics(newcomer).power,
        2,
        "the Elf choice survived phasing"
    );
    settle(&mut s);
    assert_eq!(tokens(&s, 0), 1);
}

#[test]
fn teferis_protection_phases_a_temporary_theft_back_in_on_the_borrowers_untap() {
    use crate::support::{inspect::permanent, play::spend_colorless};
    let mut s = five_color_setup(&["Teferi's Protection", "Act of Treason", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(0));

    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    assert!(s.game().is_phased_out(ogre));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(
        s.game().is_phased_out(ogre),
        "the owner's untap is too early"
    );
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(!s.game().is_phased_out(ogre));
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
}

#[test]
fn teferis_protection_phases_direct_attachments_back_with_only_live_hosts() {
    use crate::support::{
        game::move_card,
        inspect::{permanent, permanent_of},
    };
    use managym::state::game_object::AttachmentTarget;

    for remove_host in [false, true] {
        let mut s = five_color_setup(&[
            "Teferi's Protection",
            "Pacifism",
            "Swiftfoot Boots",
            "Gray Ogre",
            "Curse of Hospitality",
        ]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let host = card_of(&s, ogre);
        let aura = s.force_permanent_on_battlefield(0, "Pacifism");
        let boots = s.force_permanent_on_battlefield(0, "Swiftfoot Boots");
        let curse = s.force_permanent_on_battlefield(0, "Curse of Hospitality");
        let aura_card = card_of(&s, aura);
        let foe = AttachmentTarget::of_player(PlayerId(1));
        for (id, target) in [
            (aura, AttachmentTarget::Permanent(host)),
            (boots, AttachmentTarget::Permanent(host)),
            (curse, foe),
        ] {
            s.game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .attached_to = Some(target);
        }

        cast(&mut s, "Teferi's Protection");
        settle(&mut s);
        assert!(!s.game().is_phased_out(ogre));
        assert!([aura, boots, curse]
            .into_iter()
            .all(|id| s.game().is_phased_out(id)));
        if remove_host {
            move_card(&mut s, host, ZoneType::Graveyard);
        }
        s.advance_to_active_step(1, StepKind::Main);
        assert!(s.game().is_phased_out(boots));
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(!s.game().is_phased_out(boots));
        assert_eq!(
            permanent(&s, boots).attached_object(),
            (!remove_host).then_some(host)
        );
        assert_eq!(permanent(&s, curse).attached_to, Some(foe));
        if remove_host {
            assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
        } else {
            assert_eq!(
                permanent(&s, permanent_of(&s, aura_card).unwrap()).attached_object(),
                Some(host)
            );
        }
    }
}

#[test]
fn teferis_protection_ends_effects_that_last_while_a_phased_permanent_has_a_counter() {
    let mut s = five_color_setup(&["Teferi's Protection", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    set_counters(&mut s, ogre, CounterKind::Quest, 1);
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Object(object)],
        Modification::ModifyPt {
            power: 2,
            toughness: 2,
        },
        EffectDuration::WhileAffectedHasCounter(CounterKind::Quest),
    );
    assert_eq!(s.game().characteristics(ogre).power, 4);
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(
        s.game().state.permanents[ogre]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Quest),
        1
    );
    assert_eq!(
        s.game().characteristics(ogre).power,
        2,
        "the duration ended despite the retained counter"
    );
}

#[test]
fn teferis_protection_prevents_damage_and_player_targeting_and_ends_enchantment() {
    use crate::support::{game::five_color_unfunded_setup, inspect::permanent};
    use managym::{
        flow::event::GameEvent,
        state::{game_object::AttachmentTarget, player::ManaPayment},
    };
    let mut s = five_color_unfunded_setup(&[
        "Teferi's Protection",
        "Curse of Hospitality",
        "Lightning Bolt",
        "Hill Giant",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let curse = s.force_permanent_on_battlefield(1, "Curse of Hospitality");
    let curse_card = card_of(&s, curse);
    let attachment = Some(AttachmentTarget::of_player(PlayerId(0)));
    s.game_mut().state.permanents[curse]
        .as_mut()
        .unwrap()
        .attached_to = attachment;
    assert_eq!(permanent(&s, curse).attached_to, attachment);
    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    assert_eq!(zone_of(&s, curse_card), Some(ZoneType::Graveyard));

    s.advance_to_active_step(1, StepKind::Main);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    cast_card(&mut s, bolt);
    assert!(!offered_targets(&s).contains(&Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.drain_events();
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.advance_to_active_step(1, StepKind::EndOfCombat);
    assert!(
        !s.game()
            .state
            .events
            .iter()
            .any(|event| matches!(event, GameEvent::DamageDealt { combat: true, .. })),
        "damage itself is prevented, not just the resulting life loss"
    );
    s.assert_life(0, 20);
}

#[test]
fn teferis_protection_blocks_life_gain_before_replacement_choice() {
    use crate::support::play::{choose_mode, enter_and_settle, resolve_top};
    use managym::state::player::ManaPayment;

    for locked in [false, true] {
        let mut s = five_color_setup(&[
            "Teferi's Protection",
            "Angel of Vitality",
            "The Wind Crystal",
            "Inspiring Overseer",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        if locked {
            cast(&mut s, "Teferi's Protection");
            settle(&mut s);
        }
        enter_and_settle(&mut s, "Angel of Vitality");
        enter_and_settle(&mut s, "The Wind Crystal");
        cast(&mut s, "Inspiring Overseer");
        resolve_top(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind == ActionSpaceKind::Modal, !locked);
        if locked {
            settle(&mut s);
            s.assert_life(0, 20);
        } else {
            let mut lives = Vec::new();
            for mode in 0..2 {
                let mut branch = s.clone();
                choose_mode(&mut branch, mode);
                settle(&mut branch);
                lives.push(branch.game().state.players[0].life);
            }
            lives.sort_unstable();
            assert_eq!(lives, [23, 24]);
        }
    }
}

#[test]
fn teferis_protection_ends_a_theft_bound_to_a_phased_source() {
    use crate::support::{
        inspect::{permanent, permanent_of},
        play::enter_until_target,
    };
    use managym::state::player::ManaPayment;

    for before_theft in [false, true] {
        let mut s = five_color_setup(&["Teferi's Protection", "Master Thief", "Sol Ring"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
        s.force_permanent_on_battlefield(1, "Sol Ring");
        let thief = enter_until_target(&mut s, "Master Thief");
        assert!(s.choose_target(Target::Permanent(ring)));
        if before_theft {
            let thief = permanent_of(&s, thief).unwrap();
            s.game_mut().phase_out([thief]);
        } else {
            settle(&mut s);
            assert_eq!(permanent(&s, ring).controller, PlayerId(0));
            if s.action_space().player == Some(PlayerId(1)) {
                s.pass_priority();
            }
            cast(&mut s, "Teferi's Protection");
        }
        settle(&mut s);
        assert_eq!(s.game().is_phased_out(ring), !before_theft);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert_eq!(s.game().is_phased_out(ring), !before_theft);
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert!(!s.game().is_phased_out(ring));
        assert_eq!(permanent(&s, ring).controller, PlayerId(1));
    }
}

/// A player's protection from a quality stops matching targets, damage and
/// Auras, and nothing else (CR 702.16b, 702.16c, 702.16e).
#[test]
fn a_players_color_protection_stops_only_matching_sources() {
    let mut s = five_color_setup(&[
        "Lightning Bolt",
        "Curse of Hospitality",
        "Gray Ogre",
        "Runeclaw Bear",
    ]);
    let protect = |s: &mut Scenario, color| {
        s.game_mut().apply_continuous(
            None,
            PlayerId(1),
            [Affected::Player(PlayerId(1))],
            protection(SourceQuality::Color(color)),
            EffectDuration::EndOfTurn,
        );
    };

    // A green Aura quality leaves the red Curse attached; red removes it.
    let curse = cast(&mut s, "Curse of Hospitality");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    protect(&mut s, Color::Green);
    let mut shielded = s.clone();
    protect(&mut shielded, Color::Red);
    shielded.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(zone_of(&shielded, curse), Some(ZoneType::Graveyard));

    // Green protection prevents the green attacker's damage, not the red one's.
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, bear);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[ogre, bear]);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(zone_of(&s, curse), Some(ZoneType::Battlefield));
    s.assert_life(1, 18);

    // A red Bolt may target a player protected from green, not from red.
    protect(&mut s, Color::Red);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Player(PlayerId(0))));
    assert!(!targets.contains(&Target::Player(PlayerId(1))));
}

/// Inalla's trigger copies another nontoken Wizard for {1}; the copy has haste
/// and is exiled at the next end step. The copy entering does not trigger again.
#[test]
fn inalla_copies_an_entering_wizard_for_one_mana_and_exiles_the_copy() {
    use crate::support::play::choose;
    let mut s = five_color_setup(&["Inalla, Archmage Ritualist", "Delver of Secrets"]);
    s.game_mut().skip_trivial = false;
    s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    let delvers = |s: &Scenario| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| s.game().state[p.object].name == "Delver of Secrets")
            .count()
    };
    cast(&mut s, "Delver of Secrets");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(delvers(&s), 1);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(delvers(&s), 2);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(delvers(&s), 1, "the copy is exiled at the next end step");
}

/// The haste and the end-step exile are Inalla's own effects on the token, not
/// part of its copiable values, so a token that loses all abilities is still
/// exiled at the next end step.
#[test]
fn inalla_copy_is_exiled_even_after_losing_all_abilities() {
    use crate::support::game::until_end_of_turn;
    use crate::support::play::choose;
    let mut s = five_color_setup(&["Inalla, Archmage Ritualist", "Delver of Secrets"]);
    s.game_mut().skip_trivial = false;
    s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    let delvers = |s: &Scenario| s.battlefield_permanents_named(0, "Delver of Secrets");
    cast(&mut s, "Delver of Secrets");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let original = delvers(&s)[0];
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let copy = *delvers(&s).iter().find(|id| **id != original).unwrap();
    until_end_of_turn(&mut s, copy, Modification::LoseAllAbilities);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(delvers(&s), vec![original]);
}

/// CR 603.4: Inalla must still be the same permanent when the trigger
/// resolves; returned to hand with the trigger on the stack, nothing is copied.
#[test]
fn inalla_trigger_does_nothing_once_inalla_has_left_the_battlefield() {
    let mut s = five_color_setup(&["Inalla, Archmage Ritualist", "Delver of Secrets"]);
    s.game_mut().skip_trivial = false;
    let inalla = s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    let delvers = |s: &Scenario| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| s.game().state[p.object].name == "Delver of Secrets")
            .count()
    };
    cast(&mut s, "Delver of Secrets");
    spend_colorless(&mut s);
    for _ in 0..10 {
        if delvers(&s) == 1 && !s.game().state.stack_objects.is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(delvers(&s), 1);
    assert!(
        !s.game().state.stack_objects.is_empty(),
        "trigger on the stack"
    );
    let card = card_of(&s, inalla);
    move_card(&mut s, card, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(delvers(&s), 1, "no copy: Inalla left before resolution");
}

/// Tapping five Wizards pays for the drain even when they are summoning sick.
#[test]
fn inalla_tap_five_wizards_makes_the_target_player_lose_seven() {
    let mut s = five_color_setup(&["Inalla, Archmage Ritualist", "Delver of Secrets"]);
    let inalla = s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Delver of Secrets");
    }
    let foe = s.life(1);
    crate::support::play::activate_first(&mut s, inalla);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), foe - 7);
}

/// Inalla's copy of a Clone that entered as Delver of Secrets is a Delver, not a Clone.
#[test]
fn inalla_copy_of_a_clone_enters_as_what_the_clone_copies() {
    use crate::support::play::choose;
    let mut s = five_color_setup(&["Inalla, Archmage Ritualist", "Delver of Secrets", "Clone"]);
    s.game_mut().skip_trivial = false;
    s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    let delver = s.force_permanent_on_battlefield(0, "Delver of Secrets");
    let named = |s: &Scenario, name: &str| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| s.game().state[p.object].name == name)
            .count()
    };
    cast(&mut s, "Clone");
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(delver)));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(named(&s, "Delver of Secrets"), 3);
    assert_eq!(named(&s, "Clone"), 0);
}

/// Inalla's payment is still offered after the triggering Wizard has left the battlefield.
#[test]
fn inalla_trigger_can_still_be_paid_after_the_wizard_has_left() {
    use crate::support::play::{choose, resolve_top};
    let mut s = five_color_setup(&[
        "Inalla, Archmage Ritualist",
        "Delver of Secrets",
        "Lightning Bolt",
    ]);
    s.game_mut().skip_trivial = false;
    s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    let delvers = |s: &Scenario| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| s.game().state[p.object].name == "Delver of Secrets")
            .count()
    };
    cast(&mut s, "Delver of Secrets");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(delvers(&s), 1);
    // Inalla's trigger is on the stack; Bolt the Delver in response.
    cast(&mut s, "Lightning Bolt");
    let delver = offered_targets(&s)
        .into_iter()
        .find(|t| match t {
            Target::Permanent(p) => {
                s.game().state[s.game().state.permanents[*p].as_ref().unwrap().object].name
                    == "Delver of Secrets"
            }
            _ => false,
        })
        .expect("the Delver is targetable");
    assert!(s.choose_target(delver));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(
        delvers(&s),
        0,
        "the Delver died before the trigger resolved"
    );
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(delvers(&s), 1, "the copy of the departed Delver entered");
}

/// Inalla's trigger for a legendary Wizard still happens when the legend rule
/// then puts one of the two into the graveyard (CR 704.5j).
#[test]
fn inalla_triggers_for_a_legendary_wizard_before_the_legend_rule_acts() {
    use crate::support::play::choose;
    let mut s = five_color_setup(&["Inalla, Archmage Ritualist", "Arcanis the Omnipotent"]);
    s.game_mut().skip_trivial = false;
    s.force_permanent_on_battlefield(0, "Inalla, Archmage Ritualist");
    let arcanis = |s: &Scenario| {
        s.game()
            .state
            .permanents
            .iter()
            .flatten()
            .filter(|p| s.game().state[p.object].name == "Arcanis the Omnipotent")
            .count()
    };
    s.force_permanent_on_battlefield(0, "Arcanis the Omnipotent");
    cast(&mut s, "Arcanis the Omnipotent");
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    let mut saw_legend_rule = false;
    for _ in 0..10 {
        match s.action_space().kind {
            ActionSpaceKind::PayOrNot => break,
            ActionSpaceKind::LegendRule => {
                saw_legend_rule = true;
                s.step_action(0);
            }
            _ => s.pass_priority(),
        }
    }
    assert!(
        saw_legend_rule,
        "the legend rule applied to the second Arcanis"
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(arcanis(&s), 1);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    // The copy is a third legendary Arcanis, so the legend rule acts again.
    assert!(arcanis(&s) >= 1);
}

/// 2017-08-25: Inalla triggers once for each other nontoken Wizard that
/// enters at the same time as it.
#[test]
fn inalla_triggers_for_each_other_wizard_entering_with_it() {
    use crate::support::{game::plant_in_graveyard, play::resolve_top};
    let mut s = five_color_setup(&[
        "Inalla, Archmage Ritualist",
        "Delver of Secrets",
        "Rise of the Dark Realms",
    ]);
    s.game_mut().skip_trivial = false;
    plant_in_graveyard(&mut s, 0, "Inalla, Archmage Ritualist");
    plant_in_graveyard(&mut s, 0, "Delver of Secrets");
    plant_in_graveyard(&mut s, 0, "Delver of Secrets");
    cast(&mut s, "Rise of the Dark Realms");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(
        s.action_space().actions.len(),
        2,
        "one trigger per other Wizard that entered with Inalla"
    );
}
