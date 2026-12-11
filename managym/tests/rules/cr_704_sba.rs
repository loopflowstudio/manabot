use std::collections::BTreeMap;

use managym::state::ability::EntersUnder;
use managym::{
    agent::action::{ActionSpaceKind, ActionType},
    flow::{
        event::GameEvent,
        trigger::{DelayedTrigger, DelayedTriggerEvent},
        turn::StepKind,
    },
    state::{
        ability::{
            Ability, Condition, Effect, EffectValue, ObjectSelector, PlayerQuantity,
            PlayerSelector, TriggerCondition, TriggerSubject,
        },
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::{ObjectId, PermanentId, PlayerId},
        permanent::CounterKind,
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

use crate::support::game::*;
use crate::support::inspect::{card_of, keywords, owned_card, permanent, permanent_of, zone_of};

fn mark_deathtouch_hit(s: &mut Scenario, id: PermanentId) {
    let permanent = s.game_mut().state.permanents[id].as_mut().unwrap();
    permanent.take_damage(1);
    permanent.deathtouch_damage = true;
}

fn dragonfly_sba_scenario(seed: u64) -> (Scenario, ObjectId) {
    let swarm = deck(&[
        ("Dragonfly Swarm", 1),
        ("Firebending Lesson", 1),
        ("Island", 6),
    ]);
    let mut s = Scenario::new(swarm, deck(&[("Mountain", 40)]), seed);
    s.advance_to_active_step(0, StepKind::Main);

    let lesson = owned_card(&s, 0, "Firebending Lesson");
    move_card(&mut s, lesson, ZoneType::Graveyard);
    let swarm = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let swarm_ref = s
        .game()
        .permanent_object(swarm)
        .expect("Dragonfly object ref");

    // The death trigger's draw will attempt to draw from an empty library.
    let library = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    for object in library {
        s.game_mut().state.zones.remove_object(object);
    }
    s.game_mut().state.permanents[swarm]
        .as_mut()
        .expect("Dragonfly permanent")
        .damage = 3;

    (s, swarm_ref)
}

/// CR 704.5a — A player with 0 or less life loses the game as a state-based action.
#[test]
fn cr_704_5a_player_loses_at_zero_life() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 121);

    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().state.players[0].life = 0;

    s.pass_priority();

    s.assert_game_over();
    s.assert_winner(1);
}

/// CR 704.5a — Life below zero also loses the game.
#[test]
fn cr_704_5a_player_loses_below_zero_life() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 121);

    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().state.players[1].life = -1;

    s.pass_priority();

    s.assert_game_over();
    s.assert_winner(0);
}

/// CR 704.5b — A player who attempted to draw from an empty library loses.
#[test]
fn cr_704_5b_empty_library_draw_loses_game() {
    let mut s = Scenario::new(deck(&[]), deck(&[("Mountain", 40)]), 122);

    s.advance_until(
        |s| s.game().is_game_over(),
        "game should end from empty library draw".to_string(),
    );

    s.assert_game_over();
    s.assert_winner(1);
}

/// CR 704.3 — Life that drops below zero partway through a resolution and
/// recovers before it finishes never reaches a state-based check.
#[test]
fn cr_704_3_life_below_zero_mid_resolution_is_not_checked() {
    use crate::support::play::{cast_card, settle};

    let mut s = response_priority_setup(&["Divination"]);
    let spell = move_to_hand(&mut s, "Divination");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::deal_damage(3, ObjectSelector::you()),
        Effect::gain_life(3),
    ]
    .into();
    s.game_mut().state.players[0].life = 2;
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, spell);
    settle(&mut s);

    assert!(!s.game().is_game_over());
    s.assert_life(0, 2);
}

/// CR 121.4 / 704.5b — A player told to draw more cards than their library
/// holds draws what remains and loses at the next state-based check.
#[test]
fn cr_704_5b_drawing_past_the_library_draws_what_remains_then_loses() {
    use crate::support::{
        inspect::library,
        play::{cast_card, settle},
    };

    let mut s = response_priority_setup(&["Divination"]);
    let spell = move_to_hand(&mut s, "Divination");
    let mut remaining = library(&s, 0);
    let last = remaining.pop().unwrap();
    for object in remaining {
        s.game_mut().move_object(object, ZoneType::Exile);
    }
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, spell);
    settle(&mut s);

    assert_eq!(zone_of(&s, last), Some(ZoneType::Hand));
    s.assert_game_over();
    s.assert_winner(1);
}

/// CR 704.5g — Creature with lethal damage is destroyed.
#[test]
fn cr_704_5g_lethal_damage_destroys_creature() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        123,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    s.pass_priority();
    s.pass_priority();

    let elf = s
        .battlefield_permanents_named(0, "Llanowar Elves")
        .into_iter()
        .next()
        .expect("elf should be on battlefield");
    s.game_mut().state.permanents[elf]
        .as_mut()
        .expect("permanent should exist")
        .damage = 1;

    s.pass_priority();
    s.pass_priority();

    assert!(s
        .battlefield_permanents_named(0, "Llanowar Elves")
        .is_empty());
    assert!(s.zone_size(0, ZoneType::Graveyard) >= 1);
}

/// Losing indestructible does not make old deathtouch damage lethal. Another
/// hit does, even when the combined damage is still below toughness.
#[test]
fn cr_704_5h_deathtouch_record_expires_at_the_sba_check() {
    use crate::support::play::{cast_card, settle};
    use managym::state::player::ManaPayment;

    let mut s =
        five_color_unfunded_setup(&["Fynn, the Fangbearer", "Bite Down", "Zetalpa, Primal Dawn"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Fynn, the Fangbearer");
    let zetalpa = s.force_permanent_on_battlefield(1, "Zetalpa, Primal Dawn");
    let object = card_of(&s, zetalpa);

    let bite = |s: &mut Scenario| {
        s.set_player_mana_pool(0, "1G");
        let spell = force_new_card_in_hand(s, 0, "Bite Down");
        cast_card(s, spell);
        s.choose_target_named("Fynn, the Fangbearer");
        s.choose_target_named("Zetalpa, Primal Dawn");
        settle(s);
    };
    bite(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));

    until_end_of_turn(&mut s, zetalpa, Modification::LoseAllAbilities);
    s.pass_priority();
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    let survivor = permanent(&s, zetalpa);
    assert_eq!(survivor.damage, 1);
    assert!(!survivor.deathtouch_damage);

    s.pass_priority();
    bite(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

#[test]
fn cr_704_5h_indestructible_grantor_dies_in_the_same_batch() {
    let mut s = five_color_unfunded_setup(&["The Walls of Ba Sing Se", "Gray Ogre", "Hill Giant"]);
    let wall = s.force_permanent_on_battlefield(0, "The Walls of Ba Sing Se");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let [wall_object, ogre_object, giant_object] = [wall, ogre, giant].map(|id| card_of(&s, id));
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    assert!(keywords(&s, giant).has(Keyword::Indestructible));

    mark_deathtouch_hit(&mut s, wall);
    mark_deathtouch_hit(&mut s, ogre);
    s.game_mut().state.permanents[giant]
        .as_mut()
        .unwrap()
        .take_damage(3);
    s.pass_priority();

    assert_eq!(zone_of(&s, wall_object), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, giant_object), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Battlefield));
    let survivor = permanent(&s, ogre);
    assert_eq!(survivor.damage, 1);
    assert!(!survivor.deathtouch_damage);
}

#[test]
fn cr_704_5h_deathtouch_waits_for_the_legend_choice() {
    use crate::support::play::select_card;

    let mut s = five_color_unfunded_setup(&["Zetalpa, Primal Dawn", "Gray Ogre"]);
    let protected = s.force_permanent_on_battlefield(0, "Zetalpa, Primal Dawn");
    let second = s.force_permanent_on_battlefield(0, "Zetalpa, Primal Dawn");
    let doomed = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let [keep, legend_loser, doomed_object] = [protected, second, doomed].map(|id| card_of(&s, id));
    mark_deathtouch_hit(&mut s, doomed);
    mark_deathtouch_hit(&mut s, protected);

    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    assert_eq!(zone_of(&s, doomed_object), Some(ZoneType::Battlefield));
    select_card(&mut s, keep);

    assert_eq!(zone_of(&s, legend_loser), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, doomed_object), Some(ZoneType::Graveyard));
    let survivor = permanent(&s, protected);
    assert_eq!(survivor.damage, 1);
    assert!(!survivor.deathtouch_damage);
}

#[test]
fn cr_704_5h_deathtouch_expires_if_the_permanent_is_not_a_creature_at_the_check() {
    let mut s = five_color_unfunded_setup(&[]);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let object = card_of(&s, land);
    animate(&mut s, land);
    set_counters(&mut s, land, CounterKind::PlusOnePlusOne, 2);
    mark_deathtouch_hit(&mut s, land);
    s.game_mut()
        .state
        .effects
        .retain(|effect| effect.modification != Modification::BecomeCreature);

    assert!(!s.game().characteristics(land).is_creature());
    s.pass_priority();
    let survivor = permanent(&s, land);
    assert_eq!(survivor.damage, 1);
    assert!(!survivor.deathtouch_damage);

    until_end_of_turn(&mut s, land, Modification::BecomeCreature);
    assert!(s.game().characteristics(land).is_creature());
    s.pass_priority();
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
}

/// CR 704.3, 603.3, 117.5 — an SBA death is committed, its trigger is
/// collected and stacked, and the trigger's later empty-library draw causes a
/// fresh SBA before priority can be granted.
#[test]
fn cr_704_3_sba_trigger_sba_chain_reaches_fixpoint_before_priority() {
    let (mut s, swarm_ref) = dragonfly_sba_scenario(704_301);

    s.pass_priority();

    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let StackObject::TriggeredAbility(triggered) = &s.game().state.stack_objects[0] else {
        panic!("Dragonfly death trigger should be on the stack");
    };
    assert_eq!(triggered.source_ref(), Some(swarm_ref));
    assert!(s.game().state.pending_events.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.priority.sba_done);

    s.pass_priority();
    s.pass_priority();

    s.assert_game_over();
    s.assert_winner(1);
    assert!(s.game().state.loss(0).unwrap().deck_empty);
    assert!(s.game().state.pending_events.is_empty());
}

/// CR 704.3, 704.5a — all applicable loss SBAs are applied in the same check;
/// if both players lose, the engine reports a draw rather than choosing by
/// player iteration order.
#[test]
fn cr_704_3_simultaneous_terminal_conditions_are_a_draw() {
    let mut s = Scenario::new(
        deck(&[("Mountain", 40)]),
        deck(&[("Mountain", 40)]),
        704_302,
    );
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().state.players[0].life = 0;
    s.game_mut().state.players[1].life = 0;
    s.game_mut().state.players[0].drew_when_empty = true;
    crate::support::inspect::assert_choice_contract(&s);

    s.pass_priority();

    s.assert_game_over();
    assert_eq!(s.game().winner_index(), None);
    let causes = s.game().state.loss(0).unwrap();
    assert!(causes.life_total && causes.deck_empty);
    assert_eq!(causes.reason(), Some("deck_empty"));
    assert!(s.game().state.loss(1).unwrap().life_total);
    assert_eq!(s.action_space().kind, ActionSpaceKind::GameOver);
}

/// CR 704.3, 704.5f, 704.5g — independently applicable SBAs are one batch.
/// The external committed-event stream is serialized in exact-object order so
/// equivalent replays do not depend on storage traversal accidents.
#[test]
fn cr_704_3_multiple_simultaneous_sbas_commit_in_object_order() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        704_303,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let land = s.force_permanent_on_battlefield(0, "Mountain");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");

    animate(&mut s, land);
    s.game_mut().state.permanents[ogre]
        .as_mut()
        .expect("damaged ogre")
        .damage = 2;

    let mut expected = [
        s.game().permanent_object(land).expect("land ref"),
        s.game().permanent_object(ogre).expect("ogre ref"),
    ];
    expected.sort();
    let _ = s.game_mut().drain_events();

    s.pass_priority();

    let committed: Vec<_> = s
        .game()
        .state
        .events
        .iter()
        .filter_map(|event| match event {
            GameEvent::CardMoved {
                departed: Some(object),
                from: Some(ZoneType::Battlefield),
                to: ZoneType::Graveyard,
                ..
            } => Some(*object),
            _ => None,
        })
        .collect();
    assert_eq!(committed, expected);
    assert!(expected
        .iter()
        .all(|object_ref| s.game().object_lki(*object_ref).is_some()));
    assert!(s.game().state.pending_events.is_empty());
}

/// CR 603.6c, 704.3 — objects leaving simultaneously use the same pre-SBA
/// trigger-source snapshot. Each creature therefore sees the other creature
/// die even though committed facts have a deterministic serialization order.
#[test]
fn cr_704_3_simultaneous_departures_share_trigger_source_snapshot() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        704_306,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_ne!(first, second);

    let ability = Ability::Triggered {
        intervening_if: None,
        condition: TriggerCondition::dies(TriggerSubject::another_you_control(
            CardPredicate::creature(),
        )),
        program: vec![Effect::gain_life(1)].into(),
    };
    let mut expected_sources = Vec::new();
    for permanent_id in [first, second] {
        let object_ref = s.game().permanent_object(permanent_id).expect("ogre ref");
        expected_sources.push(object_ref);
        let object_id = s.game().state.permanents[permanent_id]
            .as_ref()
            .expect("ogre")
            .object;
        s.game_mut().state[object_id].abilities = vec![ability.clone()];
        s.game_mut().state.permanents[permanent_id]
            .as_mut()
            .expect("ogre")
            .damage = 2;
    }

    s.pass_priority();

    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    s.step_action(0);
    let mut stacked_sources: Vec<_> = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter_map(|object| match object {
            StackObject::TriggeredAbility(triggered) => triggered.source_ref(),
            _ => None,
        })
        .collect();
    expected_sources.sort();
    stacked_sources.sort();
    assert_eq!(stacked_sources, expected_sources);
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.pending_events.is_empty());
}

/// CR 400.7, 603.7 — a delayed trigger watches one exact object. A stale
/// watcher must not fire for a later incarnation of the same physical card.
#[test]
fn cr_400_7_stale_delayed_trigger_reference_is_rejected() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        704_304,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let old_permanent = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[old_permanent]
        .as_ref()
        .expect("old ogre")
        .object;
    let old_ref = s.game().permanent_object(old_permanent).expect("old ref");

    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    let new_permanent = permanent_of(&s, object).expect("new permanent");
    let new_ref = s.game().permanent_object(new_permanent).expect("new ref");
    assert_ne!(old_ref, new_ref);

    s.game_mut().state.delayed_triggers.push(DelayedTrigger {
        departed: None,
        remembered: Vec::new(),
        event: DelayedTriggerEvent::Leaves {
            watched: old_ref,
            or_exiled: true,
            controller: managym::state::ability::Actor::AnyPlayer,
        },
        controller: PlayerId(0),
        source_identity: managym::state::game_object::AbilitySource::new(object, Some(old_ref)),
        effects: managym::flow::trigger::DelayedEffects::new(vec![Effect::Move {
            unrevealed: false,
            face_down: false,
            library_end: None,
            what: ObjectSelector::This,
            to: ZoneType::Battlefield,
            tapped: true,
            transformed: false,
            attacking: false,
            under: Some(EntersUnder::Owner),
            with_counters: Vec::new(),
            entry_modifications: Vec::new(),
            linked: None,
            optional: false,
            attacking_player: None,
            attach_to: None,
        }]),
        frequency: managym::state::ability::DelayedFrequency::Once,
        expiry: managym::state::ability::DelayedExpiry::Never,
        x: 0,
    });
    s.game_mut().state.permanents[new_permanent]
        .as_mut()
        .expect("new ogre")
        .damage = 2;

    s.pass_priority();

    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    // The watcher names the departed object, so the new one's death is not
    // its event: nothing fires and nothing returns.
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 117.5, 704.3 — independently constructed games with the same seed and
/// commands cross the stabilization boundary with identical authoritative
/// hashes, event order, trigger order, and terminal result.
#[test]
fn cr_117_5_equivalent_seeded_stabilization_replay_is_identical() {
    let (mut left, _) = dragonfly_sba_scenario(704_305);
    let (mut right, _) = dragonfly_sba_scenario(704_305);

    assert_eq!(
        left.game().state.deterministic_hash(),
        right.game().state.deterministic_hash()
    );
    for step in 0..3 {
        left.pass_priority();
        right.pass_priority();
        assert_eq!(
            left.game().state.deterministic_hash(),
            right.game().state.deterministic_hash(),
            "stabilization replay diverged after command {step}"
        );
        assert_eq!(left.game().state.events, right.game().state.events);
        assert_eq!(left.action_space(), right.action_space());
    }
    left.assert_game_over();
    right.assert_game_over();
    assert_eq!(left.game().winner_index(), right.game().winner_index());
}

/// CR 704.5f/g/h, 702.12b: zero toughness is a zone move; lethal and
/// deathtouch damage destroy. Indestructible prevents only destruction.
/// This finite boundary matrix uses printed 2/2 Gray Ogre, not engine queries,
/// to compute the expected result. Both controllers exercise the same SBAs.
#[test]
fn audit_sba_toughness_damage_indestructible_boundary_matrix() {
    for controller in 0..2 {
        for toughness in [-1, 0, 1, 2] {
            for damage in [0, 1, 2] {
                for deathtouch in [false, true] {
                    for indestructible in [false, true] {
                        let deck = BTreeMap::from([
                            ("Mountain".to_string(), 8),
                            ("Gray Ogre".to_string(), 1),
                        ]);
                        let mut s = Scenario::new(deck.clone(), deck, 177_704);
                        s.advance_to_active_step(0, StepKind::Main);
                        let id = s.force_permanent_on_battlefield(controller, "Gray Ogre");
                        let perm = s.game_mut().state.permanents[id].as_mut().unwrap();
                        let object = perm.object;
                        perm.damage = damage;
                        // A deathtouch flag describes positive damage, never zero.
                        perm.deathtouch_damage = deathtouch && damage > 0;
                        until_end_of_turn(
                            &mut s,
                            id,
                            Modification::ModifyPt {
                                power: 0,
                                toughness: toughness - 2,
                            },
                        );
                        if indestructible {
                            until_end_of_turn(
                                &mut s,
                                id,
                                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                            );
                        }
                        s.pass_priority();
                        let dies = toughness <= 0
                            || (!indestructible
                                && damage > 0
                                && (damage >= toughness || deathtouch));
                        assert_eq!(
                            zone_of(&s, object),
                            Some(if dies { ZoneType::Graveyard } else { ZoneType::Battlefield }),
                            "controller={controller}, toughness={toughness}, damage={damage}, deathtouch={deathtouch}, indestructible={indestructible}"
                        );
                        assert!(!s.game().is_game_over());
                    }
                }
            }
        }
    }
}

/// Witness Protection on a Gray Ogre equipped with Leyline Axe.
pub(crate) fn enchanted_and_equipped_ogre(
) -> (Scenario, [managym::state::game_object::PermanentId; 3]) {
    use crate::support::play::{activate, cast, settle};
    use managym::state::target::Target;

    let mut s = five_color_setup(&["Witness Protection", "Leyline Axe", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let aura = cast(&mut s, "Witness Protection");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let aura = permanent_of(&s, aura).expect("aura entered");
    let axe = enters_battlefield_with_triggers(&mut s, 0, "Leyline Axe");
    s.set_player_mana_pool(0, "3");
    activate(&mut s, axe, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    (s, [ogre, aura, axe])
}

/// CR 704.5m, 704.5n, 704.5p and 301.5c read layered characteristics: an
/// Aura that loses its abilities goes to the graveyard, an Aura that stops
/// being an Aura detaches and stays, and an Equipment that becomes a
/// creature detaches and stays; an Aura that becomes a creature goes to the
/// graveyard. Unchanged, both stay attached.
#[test]
fn cr_704_5m_n_p_attachment_legality_reads_layered_characteristics() {
    use crate::support::inspect::card_of;
    use managym::state::{card::CardType, game_object::PermanentId};

    let attached = |s: &Scenario, id: PermanentId| {
        s.game().state.permanents[id]
            .as_ref()
            .and_then(|permanent| permanent.attached_object())
    };
    let (mut s, [ogre, aura, axe]) = enchanted_and_equipped_ogre();
    let ogre_object = s.game().permanent_object(ogre);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(attached(&s, aura), ogre_object, "control: still legal");
    assert_eq!(attached(&s, axe), ogre_object, "control: still legal");

    let (mut s, [_, aura, _]) = enchanted_and_equipped_ogre();
    let aura_card = card_of(&s, aura);
    until_end_of_turn(&mut s, aura, Modification::LoseAllAbilities);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(
        zone_of(&s, aura_card),
        Some(ZoneType::Graveyard),
        "an Aura without enchant (704.5m)"
    );

    let (mut s, [_, aura, _]) = enchanted_and_equipped_ogre();
    let aura_card = card_of(&s, aura);
    until_end_of_turn(
        &mut s,
        aura,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(attached(&s, aura), None, "no longer an Aura (704.5p)");
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Battlefield));

    let (mut s, [_, _, axe]) = enchanted_and_equipped_ogre();
    until_end_of_turn(&mut s, axe, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        axe,
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(2),
        },
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(attached(&s, axe), None, "an equipment creature (301.5c)");
    assert!(s.game().state.permanents[axe].is_some());

    let (mut s, [_, aura, _]) = enchanted_and_equipped_ogre();
    let aura_card = card_of(&s, aura);
    until_end_of_turn(&mut s, aura, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        aura,
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(2),
        },
    );
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(
        zone_of(&s, aura_card),
        Some(ZoneType::Graveyard),
        "an Aura creature can't enchant anything (303.4d, 704.5m)"
    );
}

fn maro_discard_then_draw() -> (Scenario, ObjectId) {
    use crate::support::{
        inspect::card_of,
        play::{cast_card, resolve_top, spend_colorless},
    };
    let mut s = five_color_setup(&["Maro", "Day of Judgment", "Forest", "Helpful Hunter"]);
    let maro = s.force_permanent_on_battlefield(0, "Maro");
    let watcher = s.force_permanent_on_battlefield(0, "Helpful Hunter");
    let watcher_card = card_of(&s, watcher);
    inject_ability(
        &mut s,
        watcher_card,
        Ability::Triggered {
            condition: TriggerCondition::State(Condition::not(Condition::at_least(
                EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                1,
            ))),
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let spell = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::DiscardHand {
            who: PlayerSelector::You,
        },
        Effect::draw_cards(7.into()),
    ]
    .into();
    assert_eq!(s.game().characteristics(maro).pt(), (2, 2));
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    assert_eq!(s.game().characteristics(maro).pt(), (1, 1));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Graveyard));
    assert_eq!(s.zone_size(0, ZoneType::Hand), 7);
    assert_eq!(s.game().characteristics(maro).pt(), (7, 7));
    let maro_card = card_of(&s, maro);
    (s, maro_card)
}

#[test]
fn maro_survives_the_discard_then_draw_of_one_resolving_spell() {
    let (s, maro) = maro_discard_then_draw();
    assert_eq!(zone_of(&s, maro), Some(ZoneType::Battlefield));
}

#[test]
fn cr_704_4_maro_survives_but_transient_empty_hand_triggers() {
    let (mut s, _) = maro_discard_then_draw();
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    crate::support::play::resolve_top(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_704_3_legend_choice_keeps_waiting_entry_and_death_triggers_together() {
    use crate::support::{
        inspect::card_of,
        play::{fork_stepping, select_card, settle},
    };

    let mut s = response_priority_setup(&[
        "Rhys the Redeemed",
        "Curious Farm Animals",
        "Helpful Hunter",
    ]);
    let first = s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    let second = s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    // Keep both legend-rule choices visible to native trivial-decision skipping.
    s.game_mut().state.permanents[second]
        .as_mut()
        .unwrap()
        .tapped = true;
    let animals = s.force_permanent_on_battlefield(0, "Curious Farm Animals");
    let doomed = card_of(&s, animals);
    until_end_of_turn(
        &mut s,
        animals,
        Modification::ModifyPt {
            power: 0,
            toughness: -1,
        },
    );
    let hunter = plant_in_graveyard(&mut s, 0, "Helpful Hunter");
    let hunter = move_card(&mut s, hunter, ZoneType::Battlefield);
    let hand_before = s.zone_size(0, ZoneType::Hand);

    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    assert!(s.game().state.stack_objects.is_empty());
    let keep = card_of(&s, first);
    select_card(&mut s, keep);

    assert_eq!(permanent_of(&s, keep), Some(first));
    assert_eq!(zone_of(&s, doomed), Some(ZoneType::Graveyard));
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().actions.len(), 2);
    let [first_order, second_order] = [0, 1].map(|index| {
        let mut branch = fork_stepping(&s, index);
        let [bottom, top] = branch.game().state.stack_objects.as_slice() else {
            panic!("both triggers should be put on the stack together");
        };
        let order = [bottom.source_object(), top.source_object()];
        assert!(order.contains(&Some(doomed)) && order.contains(&Some(hunter)));
        settle(&mut branch);
        branch.assert_life(0, 23);
        branch.assert_zone_size(0, ZoneType::Hand, hand_before + 1);
        order
    });
    assert_eq!(first_order, [second_order[1], second_order[0]]);
}

/// CR 704.5g, 122.1c — a shield counter replaces destruction by an effect,
/// not the state-based destruction for lethal damage already marked.
#[test]
fn cr_704_5g_shield_counter_does_not_replace_lethal_damage() {
    use crate::support::inspect::{card_of, counters_of, zone_of};
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let shielded = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sturdy = s.force_permanent_on_battlefield(0, "Hill Giant");
    let (dying, surviving) = (card_of(&s, shielded), card_of(&s, sturdy));
    set_counters(&mut s, shielded, CounterKind::Shield, 1);
    set_counters(&mut s, sturdy, CounterKind::Shield, 1);
    until_end_of_turn(
        &mut s,
        sturdy,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    for (id, damage) in [(shielded, 2), (sturdy, 3)] {
        s.game_mut().state.permanents[id].as_mut().unwrap().damage = damage;
    }
    // State-based actions are checked before the next player gets priority.
    s.pass_priority();

    assert_eq!(zone_of(&s, dying), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, surviving), Some(ZoneType::Battlefield));
    assert_eq!(counters_of(&s, sturdy, CounterKind::Shield), 1);
}

/// CR 704.5g, 122.1h — state-based destruction is still a move to the
/// graveyard that replacements see.
#[test]
fn cr_704_5g_lethal_damage_death_can_be_replaced() {
    let mut s = five_color_setup(&["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    set_counters(&mut s, ogre, CounterKind::Finality, 1);
    s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = 2;

    s.pass_priority();

    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}
