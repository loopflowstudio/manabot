use managym::{
    agent::action::ActionType,
    flow::{
        event::{DamageTarget, GameEvent},
        turn::StepKind,
    },
    state::{
        ability::Actor,
        card::{DamageRecipient, DamageSource, DamageTransform, EntryScope, ReplacementEffect},
        game_object::{PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

use crate::support::game::*;
use crate::support::inspect::{card_of, find_owned_card_off_battlefield, now};
use crate::support::inspect::{permanent_of, zone_of};

fn resolve_bolt_with_drivers(
    seed: u64,
    transforms: &[Option<DamageTransform>],
    target: PlayerId,
    first_replacement: Option<usize>,
) -> (i32, Vec<GameEvent>) {
    let mut s = Scenario::new(
        deck(&[("Gray Ogre", 40)]),
        deck_of("Mountain", "Lightning Bolt"),
        seed,
    );

    for transform in transforms {
        let permanent = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let object = card_of(&s, permanent);
        // Scenario-local COW definitions make these rule drivers without
        // expanding the production card pack.
        if let Some(transform) = transform {
            s.game_mut().state[object]
                .replacement_effects
                .push(ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(Actor::AnyPlayer),
                    recipient: DamageRecipient::any(Actor::You),
                    combat: None,
                    transform: transform.clone(),
                });
        }
    }

    s.force_card_in_hand(1, "Mountain");
    s.force_card_in_hand(1, "Lightning Bolt");
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    let _ = s.drain_events();

    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    assert!(s.choose_target(Target::Player(target)));
    s.pass_priority();
    s.pass_priority();

    let order_pending = matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|s| &s.decision),
        Some(managym::flow::decision::Decision::OrderReplacement { .. })
    );
    assert_eq!(order_pending, first_replacement.is_some());
    if let Some(first_replacement) = first_replacement {
        assert_eq!(s.action_space().player, Some(target));
        assert_eq!(s.life(target.0), 20, "proposal has not committed");
        crate::support::play::choose_mode(&mut s, first_replacement);
    }
    let life = s.life(target.0);
    let events = s.drain_events();
    (life, events)
}

fn committed_damage(events: &[GameEvent], player: PlayerId) -> Option<u32> {
    events.iter().find_map(|event| match event {
        GameEvent::DamageDealt {
            target: DamageTarget::Player(target),
            amount,
            ..
        } if *target == player => Some(*amount),
        _ => None,
    })
}

/// CR 615.1 — prevention modifies damage before the event commits.
#[test]
fn cr_615_prevented_damage_emits_no_committed_damage_or_life_event() {
    let (life, events) = resolve_bolt_with_drivers(
        614_001,
        &[Some(DamageTransform::Prevent(3))],
        PlayerId(0),
        None,
    );

    assert_eq!(life, 20);
    assert_eq!(committed_damage(&events, PlayerId(0)), None);
    assert!(!events.iter().any(|event| matches!(
        event,
        GameEvent::LifeChanged {
            player: PlayerId(0),
            ..
        }
    )));
}

/// CR 616.1: the affected player chooses an order on the same battlefield.
/// The chosen order is replayable; source insertion does not choose for them.
#[test]
fn cr_616_affected_player_chooses_replacement_order() {
    let drivers = &[
        Some(DamageTransform::Prevent(1)),
        Some(DamageTransform::Double),
    ];
    let first = resolve_bolt_with_drivers(614_002, drivers, PlayerId(0), Some(0));
    let replay = resolve_bolt_with_drivers(614_002, drivers, PlayerId(0), Some(0));

    assert_eq!(
        first, replay,
        "same seed and definitions must replay exactly"
    );
    assert_eq!(first.0, 16, "(3 - 1) * 2 damage");
    assert_eq!(committed_damage(&first.1, PlayerId(0)), Some(4));
    assert!(first.1.contains(&GameEvent::LifeChanged {
        player: PlayerId(0),
        old: 20,
        new: 16,
        gain_ordinal: 0,
    }));

    let (reverse_life, reverse_events) =
        resolve_bolt_with_drivers(614_002, drivers, PlayerId(0), Some(1));
    assert_eq!(reverse_life, 15, "(3 * 2) - 1 damage");
    assert_eq!(committed_damage(&reverse_events, PlayerId(0)), Some(5));
}

#[test]
fn nonmatching_replacement_preserves_the_legacy_committed_trace() {
    let baseline = resolve_bolt_with_drivers(614_003, &[None], PlayerId(1), None);
    let nonmatching = resolve_bolt_with_drivers(
        614_003,
        &[Some(DamageTransform::Prevent(3))],
        PlayerId(1),
        None,
    );

    assert_eq!(baseline, nonmatching);
    assert_eq!(baseline.0, 17);
    assert_eq!(committed_damage(&baseline.1, PlayerId(1)), Some(3));
}

/// CR 614.1c — ETB replacements modify the permanent before the move event is
/// committed and observed by triggers.
#[test]
fn cr_614_1c_enters_tapped_and_with_counters_before_card_moved_commits() {
    let mut s = Scenario::new(
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        deck(&[("Mountain", 40)]),
        614_004,
    );
    let object = find_owned_card_off_battlefield(&s, 0, "Gray Ogre");
    let object = move_card(&mut s, object, ZoneType::Hand);
    s.game_mut().state[object].replacement_effects = vec![
        ReplacementEffect::EntersTapped,
        ReplacementEffect::EntersWithCounters {
            on: EntryScope::This,
            count: 2.into(),
            condition: None,
            kind: CounterKind::PlusOnePlusOne,
        },
    ];
    let _ = s.drain_events();

    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().state.players[0].mana_pool = managym::state::mana::Mana::parse("RRR").into();
    // Re-publish the position after controlled fixture mana was supplied.
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_card(&mut s, object);
    let from = Some(ZoneType::Stack);
    let old_ref = now(&s, object);
    assert_eq!(s.game().state.live(old_ref), Some(old_ref), "spell object");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, object), Some(ZoneType::Stack));
    crate::support::play::choose_mode(&mut s, 0);

    let entered = now(&s, object);
    let permanent_id = permanent_of(&s, entered).expect("entered permanent");
    let permanent = s.game().state.permanents[permanent_id]
        .as_ref()
        .expect("entered permanent facts");
    assert!(permanent.tapped);
    assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 2);
    assert_ne!(entered, old_ref);
    assert!(s.drain_events().contains(&GameEvent::CardMoved {
        object_id: entered,
        departed: Some(old_ref),
        from,
        to: ZoneType::Battlefield,
        controller: PlayerId(0),
        face_down: false,
        discarded: false,
        visible: true,
    }));
}

#[test]
fn entry_replacements_do_not_modify_other_objects_or_nonbattlefield_moves() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        614_005,
    );
    let driver = find_owned_card_off_battlefield(&s, 0, "Gray Ogre");
    s.game_mut().state[driver].replacement_effects = vec![
        ReplacementEffect::EntersTapped,
        ReplacementEffect::EntersWithCounters {
            on: EntryScope::This,
            count: 2.into(),
            condition: None,
            kind: CounterKind::PlusOnePlusOne,
        },
    ];
    let driver = move_card(&mut s, driver, ZoneType::Graveyard);
    assert_eq!(permanent_of(&s, driver), None);

    let mountain = find_owned_card_off_battlefield(&s, 0, "Mountain");
    let mountain = move_card(&mut s, mountain, ZoneType::Battlefield);
    let permanent_id = permanent_of(&s, mountain).expect("mountain permanent");
    let permanent = s.game().state.permanents[permanent_id]
        .as_ref()
        .expect("mountain facts");
    assert!(!permanent.tapped);
    assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn lifelink_spell_uses_its_stack_controller_for_doubling_and_gain() {
    use managym::state::{card::Keyword, stack_object::StackObject};

    for competing in [false, true] {
        let mut s = Scenario::new(
            deck_of("Mountain", "Lightning Bolt"),
            deck(&[("Twinflame Tyrant", 40)]),
            614_006,
        );
        s.advance_to_active_step(0, StepKind::Main);
        s.force_permanent_on_battlefield(1, "Twinflame Tyrant");
        if competing {
            let land = s.force_permanent_on_battlefield(0, "Mountain");
            let object = card_of(&s, land);
            s.game_mut().state[object]
                .replacement_effects
                .push(ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(Actor::AnyPlayer),
                    recipient: DamageRecipient::any(Actor::You),
                    combat: None,
                    transform: DamageTransform::Prevent(1),
                });
        }
        s.game_mut().scenario_clear_hand(PlayerId(0));
        let bolt = find_owned_card_off_battlefield(&s, 0, "Lightning Bolt");
        let bolt = move_card(&mut s, bolt, ZoneType::Hand);
        s.game_mut().state.players[0].mana_pool = managym::state::mana::Mana::parse("R").into();
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        let spell = now(&s, bolt);
        s.game_mut().state[spell].keywords.insert(Keyword::Lifelink);
        let Some(StackObject::Spell(top)) = s.game_mut().state.stack_objects.last_mut() else {
            panic!("expected Lightning Bolt on the stack");
        };
        top.controller = PlayerId(1);
        s.drain_events();
        s.pass_priority();
        s.pass_priority();
        let outcome = |s: &mut Scenario| (s.drain_events(), [s.life(0), s.life(1)]);
        let verify = |(events, life): &(Vec<GameEvent>, [i32; 2]), amount: i32| {
            assert_eq!(*life, [20 - amount, 20 + amount]);
            assert_eq!(committed_damage(events, PlayerId(0)), Some(amount as u32));
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(
                        e,
                        GameEvent::LifeChanged {
                            player: PlayerId(1),
                            ..
                        }
                    ))
                    .count(),
                1
            );
        };
        if competing {
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            let mut amounts = Vec::new();
            for mode in 0..2 {
                let play = || {
                    let mut fork = s.clone();
                    crate::support::play::choose_mode(&mut fork, mode);
                    outcome(&mut fork)
                };
                let result = play();
                assert_eq!(result, play());
                let amount = 20 - result.1[0];
                verify(&result, amount);
                amounts.push(amount);
            }
            amounts.sort();
            assert_eq!(amounts, [4, 5]);
        } else {
            verify(&outcome(&mut s), 6);
        }
    }
}

#[test]
fn cr_614_5_each_doubler_applies_once_to_two_damage() {
    use crate::support::play::attack_with;
    let mut s = five_color_setup(&["Gray Ogre", "Twinflame Tyrant"]);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Twinflame Tyrant");
    }
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(committed_damage(&s.drain_events(), PlayerId(1)), Some(8));
    s.assert_life(1, 12);
}

#[test]
fn cr_616_1f_affected_creature_controller_orders_exile_and_shuffle() {
    use crate::support::{
        inspect::mode_labels,
        play::{cast_card, resolve_top, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetSpec},
        card::{CardType, CardTypes, GraveyardMover, Redirect},
        predicate::CardPredicate,
    };
    let mut s = five_color_setup(&["Gray Ogre", "Day of Judgment", "Sol Ring"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Sol Ring");
    let enchantment = card_of(&s, enchantment);
    s.game_mut().state[enchantment].types = CardTypes::new([CardType::Enchantment]);
    s.game_mut().state[enchantment]
        .replacement_effects
        .push(ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::Matching(CardPredicate::default()),
            to: Redirect::Exile,
        });
    let creature = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, creature);
    s.game_mut().state[card]
        .replacement_effects
        .push(ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::This,
            to: Redirect::OwnerLibrary {
                end: None,
                reveal: false,
            },
        });
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::destroy(ObjectSelector::Target(
        TargetSpec::Creature,
    ))];
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(creature)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2);
    for (word, zone) in [("exile", ZoneType::Exile), ("library", ZoneType::Library)] {
        let mut branch = s.clone();
        let index = labels
            .iter()
            .position(|label| label.to_lowercase().contains(word))
            .expect("replacement option");
        branch.step_action(index);
        assert_eq!(zone_of(&branch, card), Some(zone));
    }
}

/// CR 614.12: a static that would remove an entering land's abilities
/// removes its own enters-tapped replacement before it applies, so Maze's
/// End enters untapped under a board-wide loss of abilities.
#[test]
fn an_enters_tapped_land_under_a_loss_of_all_abilities_enters_untapped() {
    use crate::support::{inspect::tapped, play::play_land};
    use managym::state::{
        card::{CardType, StaticAbility, StaticScope},
        effect::Modification,
        predicate::CardPredicate,
    };
    let mut s = five_color_unfunded_setup(&["Maze's End", "Gray Ogre"]);
    let mut control = s.clone();
    let maze = play_land(&mut control, "Maze's End");
    assert!(tapped(&control, maze));

    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::All(CardPredicate::card_type(CardType::Land)),
            None,
            vec![Modification::LoseAllAbilities],
        ));
    let maze = play_land(&mut s, "Maze's End");
    assert!(!tapped(&s, maze));
}
