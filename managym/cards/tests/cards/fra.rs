use crate::{cast_prepared_insets, support::game::Scenario};

#[test]
fn prepared_insets_cast_from_exile() {
    cast_prepared_insets(&[
        ("Prudent Fateseer", "Peer Review"),
        ("Diviner of Victory", "Unwind History"),
        ("Blossom-Blessed Angel", "Seed Suture"),
        ("Carnivorous Cultivator", "Enroot"),
        ("Emergency Phytomedic", "Seed Suture"),
        ("Fatehold Chronologist", "Peer Review"),
        ("Hallway Heckler", "Vicious Verse"),
        ("Konstrari Improviser", "Soul Tether"),
        ("Pompous Battlemage", "Improvised Act"),
        ("Semester Foreseer", "Peer Review"),
        ("Theorix Metamage", "Omit Variables"),
        ("Vigorbloom Vanguard", "Seed Suture"),
        ("Void Extrapolator", "Omit Variables"),
    ]);
}

/// Heartwood Crafter's colorless mana pays Soul Tether cast from its
/// prepared exile copy but no spell from hand. Codie copies the prepared
/// spell; every viewer sees which stack spell was prepared, and the mana's
/// restriction reaches the policy as a pooled-mana fact row.
#[test]
fn heartwood_mana_pays_its_prepared_spell_but_no_hand_spell() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, five_color_unfunded_setup},
        inspect::find_owned_card_off_battlefield,
        play::{cast_card, castable, resolve_top, settle, tap_for_mana},
    };
    use managym::agent::{
        observation::Observation,
        observation_encoder::{unrepresentable_state, ObservationEncoderConfig, POOLED_MANA},
        observation_layout::{fact, stack},
        observation_rows::InputRows,
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};
    let mut s =
        five_color_unfunded_setup(&["Codie, Ravenous Codex", "Heartwood Crafter", "Gray Ogre"]);
    s.game_mut()
        .scenario_force_battlefield(PlayerId(0), "Codie, Ravenous Codex", true)
        .unwrap();
    let crafter = enter_battlefield(&mut s, "Heartwood Crafter");
    settle(&mut s);
    clear_summoning_sickness(&mut s, crafter);
    s.set_player_mana_pool(0, "RR");
    s.allow_priority_floats();
    tap_for_mana(&mut s, crafter);

    let ogre = crate::support::game::move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
    assert!(
        !castable(&mut s, ogre),
        "the {{C}} cannot pay a spell from hand"
    );
    let obs = Observation::for_player(s.game(), PlayerId(0));
    assert!(obs.agent.restricted_mana.is_empty());
    let [pooled] = &obs.agent.pooled_mana_classes[..] else {
        panic!("one pooled class: {:?}", obs.agent.pooled_mana_classes)
    };
    assert_eq!(
        pooled.restriction.as_deref(),
        Some("anything but spells from hand")
    );
    assert_eq!(pooled.mana, [0, 0, 0, 0, 0, 1]);
    assert_eq!(obs.agent.lesson_mana, [0, 0, 0, 0, 0, 1]);
    assert_eq!(unrepresentable_state(&obs), None);
    let input = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    let pooled_rows = input
        .rows("facts")
        .into_iter()
        .filter(|row| {
            let id = ((row[fact::ID_HIGH] as u32) << 16) | row[fact::ID_LOW] as u32;
            id == managym::cards::tokens::name_value(POOLED_MANA) as u32
        })
        .count();
    assert!(pooled_rows > 0, "the restricted class is a fact program");

    let tether = find_owned_card_off_battlefield(&s, 0, "Soul Tether");
    // The pool pays exactly, so the cast completes without a manual choice.
    cast_card(&mut s, tether);
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        0,
        "Soul Tether spent the {{C}} and both red"
    );
    resolve_top(&mut s);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(s.game(), viewer);
        let prepared: Vec<_> = obs
            .stack_objects
            .iter()
            .map(|object| (object.from_prepared, object.flashback))
            .collect();
        // Top first: Codie's copy above the prepared original.
        assert_eq!(prepared, [(false, false), (true, false)]);
        let input = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
        let rows: Vec<_> = input
            .rows("stack")
            .into_iter()
            .map(|row| row[stack::FROM_PREPARED])
            .collect();
        assert_eq!(rows, [0.0, 1.0]);
        let restored: Observation = serde_json::from_str(&obs.to_json()).unwrap();
        assert_eq!(restored.to_json(), obs.to_json());
    }
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        2
    );
}

/// Codie copies a spell cast from a prepared copy. Its copy is not a prepared
/// spell, an ordinary cast does not trigger it, and its activation prepares
/// each unprepared creature with a prepare spell without duplicating a copy.
#[test]
fn codie_copies_prepared_spells_and_prepares_each_creature() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        play::{activate, cast_card, pay_rest, resolve_top, settle},
    };
    use managym::state::{
        game_object::{ObjectId, PlayerId},
        stack_object::StackObject,
        zone::ZoneType,
    };
    let prepared_spells = |s: &crate::support::game::Scenario| -> Vec<bool> {
        s.game()
            .state
            .stack_objects
            .iter()
            .filter_map(|object| match object {
                StackObject::Spell(spell) => Some(spell.from_prepared),
                _ => None,
            })
            .collect()
    };
    let tethers = |s: &crate::support::game::Scenario| -> Vec<ObjectId> {
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .iter()
            .copied()
            .filter(|id| s.game().state[*id].name == "Soul Tether")
            .collect()
    };
    let mut s = five_color_setup(&["Codie, Ravenous Codex", "Konstrari Improviser", "Gray Ogre"]);
    let codie = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Codie, Ravenous Codex", true)
        .unwrap();
    enter_battlefield(&mut s, "Konstrari Improviser");
    settle(&mut s);
    let [copy] = tethers(&s)[..] else {
        panic!("one prepared Soul Tether")
    };
    cast_card(&mut s, copy);
    pay_rest(&mut s);
    assert_eq!(prepared_spells(&s), [true]);
    resolve_top(&mut s);
    assert_eq!(prepared_spells(&s), [true, false]);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        2
    );
    assert!(tethers(&s).is_empty());

    let ogre = crate::support::game::move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
    cast_card(&mut s, ogre);
    pay_rest(&mut s);
    assert_eq!(prepared_spells(&s), [false]);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);

    enter_battlefield(&mut s, "Konstrari Improviser");
    settle(&mut s);
    let kept = tethers(&s);
    assert_eq!(kept.len(), 1);
    s.set_player_mana_pool(0, "WUBRG");
    activate(&mut s, codie, 0);
    settle(&mut s);
    let prepared = tethers(&s);
    assert_eq!(prepared.len(), 2, "one copy for each Improviser");
    assert!(prepared.contains(&kept[0]));
}

#[test]
fn commons_and_annex_lands_check_their_controllers_planeswalkers_and_pay_either_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        inspect::tapped,
        play::{play_land, tapped_dual_land_pays_either_color},
    };
    use managym::state::permanent::CounterKind;

    for (name, colors) in [
        ("Dedicated Commons", "RW"),
        ("Fatehold Annex", "WU"),
        ("Formidable Commons", "BG"),
        ("Innovative Commons", "UR"),
        ("Konstrari Annex", "RG"),
        ("Meticulous Commons", "WB"),
        ("Stingerquill Annex", "BR"),
        ("Theorix Annex", "UB"),
        ("Transformative Commons", "GU"),
        ("Vigorbloom Annex", "GW"),
    ] {
        tapped_dual_land_pays_either_color(name, colors, |_, _| {});
        for controller in [0, 1] {
            let mut s = five_color_unfunded_setup(&[name, "Gray Ogre"]);
            let walker = s.force_permanent_on_battlefield(controller, "Gray Ogre");
            crate::make_planeswalker(&mut s, walker);
            set_counters(&mut s, walker, CounterKind::Loyalty, 3);
            let land = play_land(&mut s, name);
            assert_eq!(
                tapped(&s, land),
                controller != 0,
                "{name}, planeswalker seat {controller}"
            );
        }
    }
}

#[test]
fn theorist_loyalty_is_paid_before_resolution_and_shared_across_abilities() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::counters_of,
        play::{activate, offers_ability, settle},
    };
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::permanent, observation_rows::InputRows,
        },
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind},
    };
    let name = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&["Doubling Season", name]);
    enter_battlefield(&mut s, "Doubling Season");
    let jace = enter_battlefield(&mut s, name);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 6);
    activate(&mut s, jace, 0);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 7);
    assert!(s
        .battlefield_permanents_named(0, "Illusion Token")
        .is_empty());
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Illusion Token").len(), 2);
    assert!(!(0..3).any(|index| offers_ability(&mut s, jace, index)));
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let row = obs
        .agent_permanents
        .iter()
        .position(|p| p.characteristics.name == name)
        .unwrap();
    let input = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    let perm = input.row("agent_permanents", row);
    assert_eq!(perm[permanent::PRINTED_LOYALTY], 3.0);
    assert_eq!(perm[permanent::LOYALTY_ACTIVATED_THIS_TURN], 1.0);
    let restored: Observation = serde_json::from_str(&obs.to_json()).unwrap();
    assert_eq!(restored.to_json(), obs.to_json());
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert!(!offers_ability(&mut s, jace, 0));
    s.advance_to_active_step(0, StepKind::Main);
    assert!(offers_ability(&mut s, jace, 2));
}

#[test]
fn theorist_loyalty_timing_permission_preserves_quota_and_targets() {
    use crate::support::{
        game::{
            enter_battlefield, five_color_setup, player_effect, put_onto_battlefield, set_counters,
        },
        inspect::{counters_of, hand},
        play::{activate, offers_ability, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            effect::{EffectDuration, Modification},
            game_object::Target,
            permanent::CounterKind,
            predicate::CardPredicate,
        },
    };
    let name = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let jace = enter_battlefield(&mut s, name);
    let ogre = put_onto_battlefield(&mut s, 1, "Gray Ogre");
    assert!(!offers_ability(&mut s, jace, 2));
    let hand_size = hand(&s, 0).len();
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(hand(&s, 0).len(), hand_size + 1);
    s.pass_priority();
    assert!(!offers_ability(&mut s, jace, 1));
    for (subtype, allowed) in [("Chandra", false), ("Jace", true)] {
        player_effect(
            &mut s,
            0,
            Modification::LoyaltyAtInstantSpeed(Box::new(CardPredicate {
                subtype: Some(subtype.into()),
                ..Default::default()
            })),
            EffectDuration::EndOfTurn,
        );
        assert_eq!(offers_ability(&mut s, jace, 1), allowed);
    }
    activate(&mut s, jace, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(!offers_ability(&mut s, jace, 0));
    s.advance_to_active_step(0, StepKind::Main);
    let mine = enter_battlefield(&mut s, "Gray Ogre");
    set_counters(&mut s, jace, CounterKind::Loyalty, 6);
    activate(&mut s, jace, 2);
    assert!(s.game().state.permanents[jace].is_none());
    settle(&mut s);
    let cards = hand(&s, 0).len();
    assert_eq!(
        counters_of(&s, mine, CounterKind::PlusOnePlusOne),
        cards as i32
    );
}

/// A loyalty symbol makes even a mana-producing activation use the stack.
#[test]
fn theorist_loyalty_with_zero_cost_and_mana_output_uses_the_stack() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup},
        inspect::{card_of, counters_of},
        play::{activate, offers_ability, settle},
    };
    use managym::state::{
        ability::Effect,
        card::{ActivatedAbilityDefinition, LoyaltyCost},
        mana::Mana,
        permanent::CounterKind,
    };
    let name = "The Theorist, Jace Beleren";
    let mut s = five_color_unfunded_setup(&[name]);
    let jace = enter_battlefield(&mut s, name);
    let object = card_of(&s, jace);
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            loyalty: Some(LoyaltyCost::Fixed(0)),
            effects: vec![Effect::add_mana(Mana::parse("RR"))],
            ..Default::default()
        });
    activate(&mut s, jace, 3);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 3);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    assert!(!offers_ability(&mut s, jace, 0));
}

#[test]
fn minus_x_loyalty_survives_target_selection_payment_and_resolution() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup, set_counters},
        inspect::{card_of, counters_of},
        play::{activate, choose, choose_mode, settle},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        state::{
            ability::{Effect, EffectValue, ObjectSelector, TargetRequirement, TargetSpec},
            card::{ActivatedAbilityDefinition, LoyaltyCost},
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };

    let name = "The Theorist, Jace Beleren";
    for take_target in [true, false] {
        let mut s = five_color_unfunded_setup(&[name, "Gray Ogre"]);
        let jace = enter_battlefield(&mut s, name);
        let ogre = enter_battlefield(&mut s, "Gray Ogre");
        let object = card_of(&s, jace);
        // A separate source-counter cost reserves its counter before pricing X.
        let reserved = u16::from(!take_target);
        s.game_mut().state[object]
            .activated_abilities
            .push(ActivatedAbilityDefinition {
                loyalty: Some(LoyaltyCost::MinusX),
                remove_counters: (!take_target).then_some((CounterKind::Loyalty, reserved)),
                effects: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
                        effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                            TargetSpec::Creature,
                        ))],
                    },
                    Effect::GainLife {
                        amount: EffectValue::X,
                    },
                ],
                ..Default::default()
            });
        let loyalty = 256 + i32::from(reserved);
        set_counters(&mut s, jace, CounterKind::Loyalty, loyalty);
        let before = s.life(0);
        activate(&mut s, jace, 3);
        let offered: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .map(|a| match a {
                Action::ChooseMode { mode, .. } => *mode,
                _ => panic!("unexpected X offer {a:?}"),
            })
            .collect();
        assert_eq!(offered, (0..=256).collect::<Vec<_>>());
        let frame = s.game().semantic_decision_frame().unwrap();
        assert_eq!(frame.offers[256].label, "X = 256");
        choose_mode(&mut s, 256);
        assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), loyalty);
        let obs = Observation::for_player(s.game(), PlayerId(0));
        assert!(obs.continuation.iter().any(|f| f.x == 256));
        if take_target {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        let stacked = s.game().state.stack_objects.last().unwrap();
        assert_eq!(stacked.x(), 256);
        assert_eq!(
            stacked.targets(),
            if take_target {
                vec![Target::Permanent(ogre)]
            } else {
                vec![]
            }
        );
        assert!(s.game().state.permanents[jace].is_none());
        settle(&mut s);
        assert_eq!(s.life(0), before + 256);
        assert_eq!(s.game().state.permanents[ogre].is_none(), take_target);
    }
}

#[test]
fn tomik_grants_a_restriction_to_each_planeswalker_and_flying_to_a_countered_creature() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, ready, set_counters},
        inspect::keywords,
        play::{activate, command, settle},
    };
    use managym::{
        agent::action::Action,
        flow::{combat::AttackTarget, turn::StepKind},
        state::{card::Keyword, game_object::Target, permanent::CounterKind},
    };
    let tomik = "Tomik, Orzhov Lawmage";
    let walker = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&[tomik, walker, "Gray Ogre"]);
    let source = s.force_permanent_on_battlefield(0, tomik);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let jace = s.force_permanent_on_battlefield(1, walker);
    s.force_permanent_on_battlefield(1, tomik);
    set_counters(&mut s, jace, CounterKind::Loyalty, 3);
    set_counters(&mut s, first, CounterKind::PlusOnePlusOne, 1);
    ready(&mut s, tomik);
    activate(&mut s, source, 0);
    assert!(s.action_space().actions.iter().all(
        |a| matches!(a, Action::ChooseTarget {target: Target::Permanent(id), ..} if *id == first)
    ));
    assert!(s.choose_target(Target::Permanent(first)));
    settle(&mut s);
    assert!(keywords(&s, first).has(Keyword::Flying));
    for id in [first, second] {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    command(&mut s, |a| {
        matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(AttackTarget::Permanent(_)),
                ..
            }
        )
    });
    assert_eq!(s.action_space().actions.len(), 2);
    assert!(matches!(
        s.action_space().actions[0],
        Action::DeclareAttacker {
            attack: Some(AttackTarget::Player(_)),
            ..
        }
    ));
    s.declare_attack();
}

#[test]
fn empower_choices_survive_doubling_and_spend_loyalty() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, counters_of, hand},
        play::{activate, cast_owned, pay_rest, resolve_top, select_card, settle},
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Doubling Season", "Protege's Awakening"]);
    enter_battlefield(&mut s, "Doubling Season");
    enter_battlefield(&mut s, "Doubling Season");
    cast_owned(&mut s, "Protege's Awakening");
    if s.game().state.stack_objects.is_empty() {
        pay_rest(&mut s);
    }
    resolve_top(&mut s);
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
        s.step_action(0);
    }
    let candidates = s.battlefield_permanents_named(0, "Jace Token");
    assert_eq!(candidates.len(), 4);
    assert_eq!(s.action_space().actions.len(), 4);
    for id in candidates {
        let mut fork = s.clone();
        let object = card_of(&fork, id);
        select_card(&mut fork, object);
        settle(&mut fork);
        assert_eq!(fork.battlefield_permanents_named(0, "Jace Token"), [id]);
        assert_eq!(counters_of(&fork, id, CounterKind::Loyalty), 24);
        let before = hand(&fork, 0).len();
        activate(&mut fork, id, 1);
        settle(&mut fork);
        assert_eq!(hand(&fork, 0).len(), before + 1);
        assert_eq!(counters_of(&fork, id, CounterKind::Loyalty), 21);
        cast_owned(&mut fork, "Protege's Awakening");
        settle(&mut fork);
        assert_eq!(fork.battlefield_permanents_named(0, "Jace Token"), [id]);
        assert_eq!(counters_of(&fork, id, CounterKind::Loyalty), 45);
    }
}

#[test]
fn empower_measures_exiled_creatures_and_planeswalker_excess() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::counters_of,
        play::{activate, cast_owned, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let walker = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&[
        walker,
        "Gray Ogre",
        "Overwrite the Multiverse",
        "Violent Echoes",
    ]);
    let opposing = put_onto_battlefield(&mut s, 1, walker);
    let mine = put_onto_battlefield(&mut s, 0, walker);
    activate(&mut s, mine, 0);
    settle(&mut s);
    for seat in [0, 1] {
        put_onto_battlefield(&mut s, seat, "Gray Ogre");
    }
    cast_owned(&mut s, "Overwrite the Multiverse");
    settle(&mut s);
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 3);
    assert_eq!(counters_of(&s, mine, CounterKind::Loyalty), 4);
    cast_owned(&mut s, "Violent Echoes");
    assert!(s.choose_target(Target::Permanent(opposing)));
    settle(&mut s);
    assert!(s.game().state.permanents[opposing].is_none());
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 6);
}

#[test]
fn empower_resolves_after_lethal_damage_but_requires_legal_targets() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{card_of, counters_of},
        play::{cast_owned, pay_rest, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_setup(&["Gray Ogre", "Academic Ascent", "No Admittance"]);
    let gone = put_onto_battlefield(&mut s, 1, "Gray Ogre");
    cast_owned(&mut s, "Academic Ascent");
    assert!(s.choose_target(Target::Permanent(gone)));
    if s.game().state.stack_objects.is_empty() {
        pay_rest(&mut s);
    }
    let card = card_of(&s, gone);
    s.game_mut().move_object(card, ZoneType::Hand);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Jace Token").is_empty());
    let ogre = put_onto_battlefield(&mut s, 1, "Gray Ogre");
    cast_owned(&mut s, "No Admittance");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);
}

#[test]
fn empower_entry_and_way_triggers_put_counters_on_the_same_jace() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::counters_of,
        play::{cast_owned, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let cards = [
        ("Arcane Amphisbaena", 2),
        ("Keeper of the Quiet Hour", 2),
        ("Mindseeker Oculus", 4),
        ("Theorist's Proxy", 3),
        ("Way of the Mentor", 5),
        ("Way of the Necromancer", 2),
    ];
    let mut names: Vec<_> = cards.iter().map(|(name, _)| *name).collect();
    names.extend([
        "Inspired Tethermage",
        "Inspiring Overseer",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let mut s = five_color_setup(&names);
    let mage = put_onto_battlefield(&mut s, 0, "Inspired Tethermage");
    let mut total = 0;
    for (i, (name, amount)) in cards.iter().enumerate() {
        s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
        cast_owned(&mut s, name);
        settle(&mut s);
        total += amount;
        let walkers = s.battlefield_permanents_named(0, "Jace Token");
        assert_eq!(walkers.len(), 1, "{name}");
        assert_eq!(
            counters_of(&s, walkers[0], CounterKind::Loyalty),
            total,
            "{name}"
        );
        assert_eq!(
            counters_of(&s, mage, CounterKind::PlusOnePlusOne),
            i as i32 + 1,
            "{name}"
        );
    }
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "R");
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), total + 1);
    s.set_player_mana_pool(0, "2W");
    cast_owned(&mut s, "Inspiring Overseer");
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), total + 2);
}

#[test]
fn proxy_protects_the_next_cast_and_plan_counts_only_noncreature_casts() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{counters_of, now, zone_of},
        play::{activate, cast_owned, settle},
    };
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_rows::InputRows,
        },
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            player::ManaPayment,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&[
        "Plan for All Outcomes",
        "Theorist's Proxy",
        "Counterspell",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let proxy = put_onto_battlefield(&mut s, 0, "Theorist's Proxy");
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    put_onto_battlefield(&mut s, 0, "Plan for All Outcomes");
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    activate(&mut s, proxy, 0);
    settle(&mut s);
    let waiting = Observation::for_player(s.game(), PlayerId(0));
    let permission = waiting
        .agent
        .effects
        .iter()
        .find(|effect| effect.modification == "CantBeCountered")
        .unwrap();
    assert!(permission
        .description
        .as_deref()
        .unwrap()
        .contains("next spell you cast"));
    InputRows::read(&waiting, &ObservationEncoderConfig::default()).unwrap();
    for expected in [ZoneType::Battlefield, ZoneType::Graveyard] {
        s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
        let ogre = cast_owned(&mut s, "Gray Ogre");
        let spell = now(&s, ogre);
        let obs = Observation::for_player(s.game(), PlayerId(1));
        let protected = obs
            .shared_effects
            .as_deref()
            .unwrap_or_default()
            .iter()
            .find(|effect| effect.effect.modification == "CantBeCountered");
        if expected == ZoneType::Battlefield {
            InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
            assert_eq!(
                protected.unwrap().members[0].target.object_id,
                Some(obs.stack_objects[0].stack_object_id)
            );
        } else {
            assert!(protected.is_none());
        }
        cast_owned(&mut s, "Counterspell");
        assert!(s.choose_target(Target::StackSpell(spell)));
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(expected));
        let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
        assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 4);
    }
}

#[test]
fn empower_spells_and_graveyard_activation_keep_their_other_instructions() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{counters_of, now, zone_of},
        play::{activate_card, cast_owned, choose_mode, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
        player::ManaPayment,
        zone::ZoneType,
    };
    let mut s = five_color_setup(&[
        "Campus Crier",
        "Hexhaven Battalion",
        "Rewrite Regrets",
        "Gray Ogre",
        "Vraska's Final Mercy",
        "Fatehold Charm",
        "Solve for Disappointment",
        "Tam's Resistance",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let crier = move_from_library(&mut s, 0, "Campus Crier", ZoneType::Graveyard);
    activate_card(&mut s, crier, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, crier), Some(ZoneType::Exile));
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 2);

    s.set_player_mana_pool(0, "4WW");
    cast_owned(&mut s, "Hexhaven Battalion");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Cadet").len(), 3);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 4);

    let ogre = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "3B");
    cast_owned(&mut s, "Rewrite Regrets");
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 6);

    let life = s.life(0);
    s.set_player_mana_pool(0, "BB");
    cast_owned(&mut s, "Vraska's Final Mercy");
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(s.life(0), life - 2);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 12);

    s.set_player_mana_pool(0, "WU");
    cast_owned(&mut s, "Fatehold Charm");
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 14);

    let discard = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    s.set_player_mana_pool(0, "1B");
    cast_owned(&mut s, "Solve for Disappointment");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 15);

    let returned = s.game().state.permanent_of(now(&s, ogre)).unwrap();
    s.set_player_mana_pool(0, "1G");
    cast_owned(&mut s, "Tam's Resistance");
    assert!(s.choose_target(Target::Permanent(returned)));
    settle(&mut s);
    assert_eq!(counters_of(&s, returned, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 19);
}

#[test]
fn enforcer_counts_creatures_on_resolution_and_machinations_allows_one_activation() {
    use crate::support::{
        game::{
            clear_summoning_sickness, enter_battlefield, five_color_setup, put_onto_battlefield,
        },
        inspect::{card_of, counters_of},
        play::{activate, attack_with, cast_owned, offers_ability, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Repurposed Enforcer", "Gray Ogre", "Jace's Machinations"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let enforcer = enter_battlefield(&mut s, "Repurposed Enforcer");
    clear_summoning_sickness(&mut s, enforcer);
    let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, enforcer);
    let removed = card_of(&s, ogre);
    s.game_mut().move_object(removed, ZoneType::Hand);
    settle(&mut s);
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert!(!offers_ability(&mut s, jace, 0));
    s.set_player_mana_pool(0, "2U");
    cast_owned(&mut s, "Jace's Machinations");
    settle(&mut s);
    if s.action_space().player == Some(managym::state::game_object::PlayerId(1)) {
        s.pass_priority();
    }
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 9);
    activate(&mut s, jace, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 8);
    assert!(!offers_ability(&mut s, jace, 1));
}

/// Each ultimate spends the last counter before its emblem enters. The emblem
/// stays on the original side when another copy or an opponent casts a spell.
#[test]
fn emblems_buff_only_their_controllers_creatures_after_the_walker_dies() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        inspect::card_of,
        play::{activate, settle},
    };
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::card, observation_rows::InputRows,
        },
        cards::content_pack::default_content_pack,
        state::{
            card::CardDefId,
            game_object::{ObjectKind, PlayerId},
            permanent::CounterKind,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Ajani Resolute", "Vivien Reid", "Gray Ogre"]);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for (index, (name, cost)) in [
        ("Ajani Resolute", 10),
        ("Vivien Reid", 8),
        ("Vivien Reid", 8),
    ]
    .into_iter()
    .enumerate()
    {
        let walker = enter_battlefield(&mut s, name);
        set_counters(&mut s, walker, CounterKind::Loyalty, cost);
        activate(&mut s, walker, 2);
        settle(&mut s);
        assert!(s.battlefield_permanents_named(0, name).is_empty());
        let total = 2 + 2 * (index as i32 + 1);
        assert_eq!(s.game().object_pt(card_of(&s, ogre)), (total, total));
        assert_eq!(s.game().object_pt(card_of(&s, other)), (2, 2));
        for seat in [0, 1] {
            let obs = Observation::for_player(s.game(), PlayerId(seat));
            let (cards, permanents) = if seat == 0 {
                (&obs.agent_cards, &obs.agent_permanents)
            } else {
                (&obs.opponent_cards, &obs.opponent_permanents)
            };
            let emblems: Vec<_> = cards
                .iter()
                .filter(|row| row.zone == ZoneType::Command)
                .collect();
            assert_eq!(emblems.len(), index + 1);
            assert!(emblems
                .iter()
                .all(|e| !e.is_token && e.text_box.contains("+2/+2")));
            let view = permanents
                .iter()
                .find(|p| p.characteristics.name == "Gray Ogre")
                .unwrap();
            assert_eq!(view.characteristics.keywords.indestructible, index > 0);
            let config = ObservationEncoderConfig::default();
            let rows = InputRows::read(&obs, &config).unwrap();
            let card_table = if seat == 0 {
                "agent_cards"
            } else {
                "opponent_cards"
            };
            let command_slots: Vec<_> = rows
                .rows(card_table)
                .iter()
                .enumerate()
                .filter(|(_, row)| row[card::ZONE_COMMAND] == 1.0)
                .map(|(slot, _)| slot)
                .collect();
            assert_eq!(command_slots.len(), index + 1);
            for (slot, emblem) in command_slots.into_iter().zip(&emblems) {
                let joined = rows.seat("semantic_cards", seat)[slot][0];
                assert_eq!(joined, (emblem.registry_key + 1) as f32);
                let def = default_content_pack()
                    .definition(CardDefId(emblem.registry_key as u32))
                    .expect("emblem definition in catalog");
                assert_eq!(def.kind, ObjectKind::Emblem);
                assert!(!def.statics.is_empty());
            }
        }
    }
}

#[test]
fn kaito_emblem_creates_ninjas_for_spells_cast_by_either_player() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_from_library, set_counters},
        play::{activate, cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Kaito, Cunning Infiltrator", "Gray Ogre"]);
    let kaito = enter_battlefield(&mut s, "Kaito, Cunning Infiltrator");
    set_counters(&mut s, kaito, CounterKind::Loyalty, 9);
    activate(&mut s, kaito, 2);
    settle(&mut s);
    for seat in [0, 1] {
        s.advance_to_active_step(seat, StepKind::Main);
        s.set_player_mana_pool(seat, "2R");
        let ogre = move_from_library(&mut s, seat, "Gray Ogre", ZoneType::Hand);
        cast_card(&mut s, ogre);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Ninja Token").len(),
            seat + 1
        );
        assert!(s.battlefield_permanents_named(1, "Ninja Token").is_empty());
    }
}

#[test]
fn chandra_offers_the_exiled_spell_at_full_cost_or_deals_two() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, pin_top},
        play::{activate, resolve_top, settle},
    };
    use managym::agent::action::Action;
    for (top, mana, cast) in [
        ("Gray Ogre", "2R", true),
        ("Gray Ogre", "2R", false),
        ("Gray Ogre", "", false),
        ("Mountain", "2R", false),
    ] {
        let mut s = five_color_setup(&["Chandra, Torch of Defiance", "Gray Ogre"]);
        let chandra = enter_battlefield(&mut s, "Chandra, Torch of Defiance");
        pin_top(&mut s, &[top]);
        s.set_player_mana_pool(0, mana);
        let life = s.life(1);
        activate(&mut s, chandra, 0);
        resolve_top(&mut s);
        let candidate = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::SelectCard { .. }));
        assert_eq!(candidate.is_some(), top == "Gray Ogre" && mana == "2R");
        if cast {
            s.step_action(candidate.unwrap());
        }
        settle(&mut s);
        assert_eq!(s.life(1), life - if cast { 0 } else { 2 });
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            usize::from(cast)
        );
    }
}

#[test]
fn chandra_emblem_is_the_source_of_its_targeted_damage() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        play::{activate, cast_owned, settle, settle_targeting_opponent},
    };
    use managym::{
        flow::event::GameEvent,
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Chandra, Torch of Defiance", "Gray Ogre"]);
    let walker = enter_battlefield(&mut s, "Chandra, Torch of Defiance");
    set_counters(&mut s, walker, CounterKind::Loyalty, 7);
    activate(&mut s, walker, 3);
    settle(&mut s);
    let emblem = s
        .game()
        .state
        .zones
        .top(ZoneType::Command, PlayerId(0))
        .unwrap();
    let life = s.life(1);
    cast_owned(&mut s, "Gray Ogre");
    if s.game().state.stack_objects.is_empty() {
        crate::support::play::pay_rest(&mut s);
    }
    settle_targeting_opponent(&mut s);
    assert_eq!(s.life(1), life - 5);
    assert!(s.game().state.events.iter().any(|event| matches!(event, GameEvent::DamageDealt {source: Some(source), amount: 5, ..} if *source == emblem)));
}

#[test]
fn ajanis_pridemate_and_ajani_each_trigger_on_the_same_life_gain() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        inspect::counters_of,
        play::{activate, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Ajani Resolute"]);
    let ajani = enter_battlefield(&mut s, "Ajani Resolute");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 5);
    activate(&mut s, ajani, 1);
    settle(&mut s);
    let cat = s.battlefield_permanents_named(0, "Ajani's Pridemate")[0];
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let life = s.life(0);
    activate(&mut s, ajani, 0);
    settle(&mut s);
    assert_eq!(s.life(0), life + 1);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 2);
    assert_eq!(counters_of(&s, cat, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn vivien_selects_a_creature_from_four_and_can_destroy_a_flyer() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, pin_top},
        inspect::{card_of, zone_of},
        play::{activate, choose, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Vivien Reid", "Gray Ogre", "Lightning Bolt", "Wind Drake"]);
    let vivien = enter_battlefield(&mut s, "Vivien Reid");
    let top = pin_top(
        &mut s,
        &["Lightning Bolt", "Gray Ogre", "Forest", "Mountain"],
    );
    activate(&mut s, vivien, 0);
    resolve_top(&mut s);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard {object, ..} if *object == top[0])));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard {object, ..} if *object == top[1]),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let flyer = enter_battlefield(&mut s, "Wind Drake");
    let object = card_of(&s, flyer);
    activate(&mut s, vivien, 1);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(flyer)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

#[test]
fn kaitos_ninja_hits_a_player_and_adds_loyalty() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::counters_of,
        play::{activate, attack_with, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Kaito, Cunning Infiltrator"]);
    let kaito = enter_battlefield(&mut s, "Kaito, Cunning Infiltrator");
    activate(&mut s, kaito, 1);
    settle(&mut s);
    let ninja = s.battlefield_permanents_named(0, "Ninja Token")[0];
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, kaito, 0);
    assert!(s.choose_target(Target::Permanent(ninja)));
    settle(&mut s);
    s.advance_to_step(StepKind::DeclareAttackers);
    let life = s.life(1);
    attack_with(&mut s, ninja);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.life(1), life - 2);
    assert_eq!(counters_of(&s, kaito, CounterKind::Loyalty), 3);
}

#[test]
fn chandras_red_mana_uses_the_stack_and_her_damage_targets_a_creature() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, zone_of},
        play::{activate, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, mana::Mana, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Chandra, Torch of Defiance", "Gray Ogre"]);
    let chandra = enter_battlefield(&mut s, "Chandra, Torch of Defiance");
    s.set_player_mana_pool(0, "");
    activate(&mut s, chandra, 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.mana(), &Mana::default());
    settle(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("RR")
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let object = card_of(&s, ogre);
    activate(&mut s, chandra, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

/// The Way cycle's printed index for a planeswalker's first granted ability:
/// grants follow its own abilities in timestamp order.
fn printed_abilities(
    s: &crate::support::game::Scenario,
    walker: managym::state::game_object::PermanentId,
) -> usize {
    let object = crate::support::inspect::card_of(s, walker);
    s.game().state[object].activated_abilities.len()
}

/// A Way grants every planeswalker its controller controls a loyalty ability
/// that shares the holder's one loyalty activation each turn and leaves with
/// the Way. Four Ways over six planeswalkers offer every grant on each.
#[test]
fn way_grants_share_the_holders_loyalty_quota_and_leave_with_the_way() {
    use crate::support::{
        game::{five_color_setup, move_card, set_counters},
        inspect::{card_of, counters_of, keywords, offer_labels},
        play::{activate, offers_ability, settle},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind, zone::ZoneType},
    };
    let theorist = "The Theorist, Jace Beleren";
    let walkers = [
        theorist,
        "Ajani Resolute",
        "Vivien Reid",
        "Kaito, Cunning Infiltrator",
        "Chandra, Torch of Defiance",
    ];
    let ways = [
        "Way of the Wildspeaker",
        "Way of the Healer",
        "Way of the Warlord",
        "Way of the Deathbringer",
    ];
    let mut names = walkers.to_vec();
    names.extend(ways);
    names.push("Way of the Mentor");
    let mut s = five_color_setup(&names);
    let jace = s.force_permanent_on_battlefield(0, theorist);
    let wildspeaker = s.force_permanent_on_battlefield(0, ways[0]);
    set_counters(&mut s, jace, CounterKind::Loyalty, 6);
    let granted = printed_abilities(&s, jace);
    assert_eq!(granted, 3);
    assert!(offers_ability(&mut s, jace, granted));
    assert!(offer_labels(&s)
        .iter()
        .any(|label| label.contains("[−4]") && label.contains("Beast")));
    activate(&mut s, jace, granted);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 2);
    settle(&mut s);
    let beasts = s.battlefield_permanents_named(0, "Beast Token");
    assert_eq!(beasts.len(), 1);
    assert!(keywords(&s, beasts[0]).has(Keyword::Trample));
    assert!(!(0..=granted).any(|index| offers_ability(&mut s, jace, index)));

    // A printed activation spends the same quota as the granted one.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, jace, CounterKind::Loyalty, 6);
    activate(&mut s, jace, 0);
    settle(&mut s);
    assert!(!offers_ability(&mut s, jace, granted));

    // The grant ends when the Way leaves the battlefield.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(offers_ability(&mut s, jace, granted));
    let object = card_of(&s, wildspeaker);
    move_card(&mut s, object, ZoneType::Graveyard);
    assert!(!offers_ability(&mut s, jace, granted));
    assert_eq!(
        s.game().characteristics(jace).activated_abilities.len(),
        granted
    );

    // Four Ways over six planeswalkers: every holder offers every grant.
    for way in ways {
        s.force_permanent_on_battlefield(0, way);
    }
    let mut holders = vec![jace];
    for walker in &walkers[1..] {
        let holder = s.force_permanent_on_battlefield(0, walker);
        set_counters(&mut s, holder, CounterKind::Loyalty, 10);
        holders.push(holder);
    }
    // The sixth planeswalker is the Jace token Way of the Mentor empowers.
    crate::support::play::enter_and_settle(&mut s, "Way of the Mentor");
    holders.extend(s.battlefield_permanents_named(0, "Jace Token"));
    assert_eq!(holders.len(), 6);
    for walker in &holders {
        set_counters(&mut s, *walker, CounterKind::Loyalty, 10);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    for walker in holders {
        let printed = printed_abilities(&s, walker);
        let offered: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ActivateAbility {
                    permanent,
                    ability_index,
                    ..
                } if *permanent == walker && *ability_index >= printed => Some(*ability_index),
                _ => None,
            })
            .collect();
        assert_eq!(offered, (printed..printed + 4).collect::<Vec<_>>());
    }
}

/// Way of the Warlord's two target clauses are independent: the player is
/// still dealt damage when no creature or planeswalker is chosen.
#[test]
fn warlord_grant_hits_the_player_with_or_without_a_creature_target() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };
    let theorist = "The Theorist, Jace Beleren";
    for target_ogre in [false, true] {
        let mut s = five_color_setup(&[theorist, "Way of the Warlord", "Gray Ogre"]);
        let jace = s.force_permanent_on_battlefield(0, theorist);
        s.force_permanent_on_battlefield(0, "Way of the Warlord");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        set_counters(&mut s, jace, CounterKind::Loyalty, 4);
        let life = s.life(1);
        activate(&mut s, jace, 3);
        if target_ogre {
            assert!(s.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(s.life(1), life - 2);
        assert_eq!(s.game().state.permanents[ogre].is_none(), target_ogre);
        assert!(s.game().state.permanents[jace].is_none());
    }
}

/// Granted abilities whose instructions already compose: Healer's Cadet and
/// surveil, Pyromancer's {R} on the stack, Deathbringer's optional sacrifice,
/// Cryomancer's copy of the next instant and Avatar's counters per land.
#[test]
fn way_grants_resolve_through_their_holders() {
    use crate::support::{
        game::{five_color_setup, move_from_library, set_counters},
        inspect::{card_of, counters_of},
        play::{
            activate, cast_owned, choose, fork_choosing, fork_selecting, play_land, resolve_top,
            settle, target_opponent,
        },
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let theorist = "The Theorist, Jace Beleren";
    let setup = |way: &str, extra: &[&str]| {
        let mut names = vec![theorist, way];
        names.extend(extra);
        let mut s = five_color_setup(&names);
        let jace = s.force_permanent_on_battlefield(0, theorist);
        s.force_permanent_on_battlefield(0, way);
        set_counters(&mut s, jace, CounterKind::Loyalty, 10);
        (s, jace)
    };

    let (mut s, jace) = setup("Way of the Healer", &[]);
    activate(&mut s, jace, 3);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Cadet").len(), 1);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 8);

    let (mut s, jace) = setup("Way of the Pyromancer", &[]);
    s.set_player_mana_pool(0, "");
    s.allow_priority_floats();
    activate(&mut s, jace, 3);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 11);

    let (mut s, jace) = setup("Way of the Deathbringer", &["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, jace, 3);
    resolve_top(&mut s);
    let mut sacrificed = fork_selecting(&s, card_of(&s, ogre));
    settle(&mut sacrificed);
    assert!(sacrificed.game().state.permanents[ogre].is_none());
    assert_eq!(
        sacrificed
            .battlefield_permanents_named(0, "Beast Token")
            .len(),
        1
    );
    let mut kept = fork_choosing(&s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut kept);
    assert!(kept.game().state.permanents[ogre].is_some());
    assert!(kept
        .battlefield_permanents_named(0, "Beast Token")
        .is_empty());

    let (mut s, jace) = setup("Way of the Cryomancer", &["Lightning Bolt"]);
    activate(&mut s, jace, 3);
    settle(&mut s);
    let total = s.life(0) + s.life(1);
    s.set_player_mana_pool(0, "R");
    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0) + s.life(1), total - 6, "the Bolt and its copy");

    let (mut s, jace) = setup("Avatar of Burgeoning Echoes", &[]);
    let avatar = s.battlefield_permanents_named(0, "Avatar of Burgeoning Echoes")[0];
    move_from_library(&mut s, 0, "Forest", ZoneType::Hand);
    play_land(&mut s, "Forest");
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Jace Token");
    assert_eq!(tokens.len(), 1, "landfall empowers a Jace token");
    assert_eq!(counters_of(&s, tokens[0], CounterKind::Loyalty), 2);
    let lands: usize = ["Plains", "Island", "Swamp", "Mountain", "Forest"]
        .iter()
        .map(|land| s.battlefield_permanents_named(0, land).len())
        .sum();
    activate(&mut s, jace, 3);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: managym::state::game_object::Target::Permanent(p), .. } if *p == avatar),
    );
    settle(&mut s);
    assert_eq!(
        counters_of(&s, avatar, CounterKind::PlusOnePlusOne),
        lands as i32
    );
}

/// Sanctum Lurker keeps planeswalkers at 0 loyalty, grants them a +2 they
/// can still activate, and exempts nothing else: the legend rule applies,
/// and they die once the Lurker leaves.
#[test]
fn sanctum_lurker_keeps_zero_loyalty_planeswalkers_until_it_leaves() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, counters_of},
        play::{activate, cast_owned, enter_and_settle, settle, target_opponent},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let theorist = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&["Sanctum Lurker", theorist, "Lightning Bolt"]);
    enter_and_settle(&mut s, "Sanctum Lurker");
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);
    activate(&mut s, jace, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 0);
    assert!(
        s.game().state.permanents[jace].is_some(),
        "0 loyalty is kept"
    );

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let life = (s.life(0), s.life(1));
    activate(&mut s, jace, 2);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (life.0 + 1, life.1 - 1));
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 2);

    let first = s.force_permanent_on_battlefield(0, theorist);
    let second = s.force_permanent_on_battlefield(0, theorist);
    s.set_player_mana_pool(0, "R");
    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(
        [first, second]
            .iter()
            .filter(|walker| s.game().state.permanents[**walker].is_some())
            .count(),
        1,
        "the legend rule still applies"
    );

    let lurker = s.battlefield_permanents_named(0, "Sanctum Lurker")[0];
    crate::support::game::set_counters(&mut s, jace, CounterKind::Loyalty, 0);
    let object = card_of(&s, lurker);
    move_card(&mut s, object, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "R");
    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[jace].is_none());
}

/// Loyalty activations are events: Mind Sculptor draws only for one that
/// removed two or more counters, Paradox gains life and a land play for
/// each, printed or granted, and the turn's count reaches the policy.
#[test]
fn loyalty_activation_triggers_read_the_cost_paid() {
    use crate::support::{
        game::{five_color_setup, move_from_library, set_counters},
        inspect::hand,
        play::{activate, choose, settle},
    };
    use managym::{
        agent::{
            action::Action,
            observation::Observation,
            observation_encoder::{ObservationEncoderConfig, TURN_STATE_DIM},
            observation_layout::turn_state,
            observation_rows::InputRows,
        },
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };
    let theorist = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&[
        theorist,
        "Ajani Resolute",
        "Way of the Mind Sculptor",
        "Way of the Paradox",
        "Way of the Wildspeaker",
    ]);
    s.force_permanent_on_battlefield(0, "Way of the Mind Sculptor");
    s.force_permanent_on_battlefield(0, "Way of the Paradox");
    s.force_permanent_on_battlefield(0, "Way of the Wildspeaker");
    let jace = s.force_permanent_on_battlefield(0, theorist);
    let ajani = s.force_permanent_on_battlefield(0, "Ajani Resolute");
    set_counters(&mut s, jace, CounterKind::Loyalty, 6);
    set_counters(&mut s, ajani, CounterKind::Loyalty, 6);
    let lands: Vec<_> = (0..3)
        .map(|_| move_from_library(&mut s, 0, "Forest", ZoneType::Hand))
        .collect();
    let (cards, life) = (hand(&s, 0).len(), s.life(0));

    // +1 removes nothing: no draw, one life and one land play.
    activate(&mut s, jace, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
    // Ajani's 0 gains a life too; its own trigger adds a loyalty counter.
    activate(&mut s, ajani, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
    assert_eq!(s.life(0), life + 3);
    assert_eq!(
        s.game().state.turn.history[0].loyalty_abilities_activated,
        2
    );
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let input = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    assert_eq!(
        input.row("player_turn_state", 0)[turn_state::LOYALTY_ABILITIES_ACTIVATED],
        2.0
    );
    assert_eq!(input.row("player_turn_state", 0).len(), TURN_STATE_DIM);
    for land in &lands {
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if object == land),
        );
    }
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { .. })));

    // A granted [−4] removes four: Mind Sculptor draws.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(
        s.game().state.turn.history[0].loyalty_abilities_activated,
        0
    );
    let cards = hand(&s, 0).len();
    activate(&mut s, jace, 3);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// Kiora's attack trigger checks the turn's loyalty activations; her grant
/// makes a hexproof Leviathan. Gideon punishes each opposing creature entry
/// and loyalty activation.
#[test]
fn kiora_and_gideon_read_loyalty_activations() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::{keywords, observed, tapped},
        play::{activate, attack_with, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind},
    };
    let theorist = "The Theorist, Jace Beleren";
    for activated in [false, true] {
        let mut s = five_color_setup(&[theorist, "Kiora of Salt and Sand", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Kiora of Salt and Sand");
        let jace = s.force_permanent_on_battlefield(0, theorist);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        set_counters(&mut s, jace, CounterKind::Loyalty, 8);
        if activated {
            activate(&mut s, jace, 3);
            settle(&mut s);
            let leviathans = s.battlefield_permanents_named(0, "Leviathan Token");
            assert_eq!(leviathans.len(), 1);
            assert!(keywords(&s, leviathans[0]).has(Keyword::Hexproof));
        }
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, ogre);
        settle(&mut s);
        assert_eq!(!tapped(&s, ogre), activated);
        assert_eq!(observed(&s, ogre).cant_be_blocked_this_turn, activated);
    }

    let mut s = five_color_setup(&[theorist, "Gideon the Oathless"]);
    s.force_permanent_on_battlefield(0, "Gideon the Oathless");
    let jace = s.force_permanent_on_battlefield(1, theorist);
    set_counters(&mut s, jace, CounterKind::Loyalty, 3);
    s.advance_to_active_step(1, StepKind::Main);
    let life = s.life(1);
    activate(&mut s, jace, 0);
    settle(&mut s);
    assert_eq!(
        s.life(1),
        life - 2,
        "one for the activation, one for the Illusion"
    );
}

#[test]
fn ajani_unrelenting_loyalty_abilities() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand},
        inspect::{counters_of, keywords},
        play::{activate, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };

    // +1 triggers Cadet creation, then pumps team +1/+0 and haste until end of turn.
    let mut s = five_color_setup(&["Ajani Unrelenting", "Gray Ogre", "Plains"]);
    let ajani = enter_battlefield(&mut s, "Ajani Unrelenting");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 5);
    activate(&mut s, ajani, 0);
    settle(&mut s);
    // Trigger resolves BEFORE +1 (stack LIFO), so the newly created Cadet also gets +1/+0 and haste!
    let cadets = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(cadets.len(), 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 2));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    assert_eq!(s.game().characteristics(cadets[0]).pt(), (3, 2));
    assert!(keywords(&s, cadets[0]).has(Keyword::Haste));

    // -2 discards your hand, then draws a card for each creature you control (including the new Cadet!).
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    move_to_hand(&mut s, "Plains");
    move_to_hand(&mut s, "Plains");
    let creatures_before = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, PlayerId(0))
        .iter()
        .filter_map(|&obj| s.game().state.permanent_of(obj))
        .filter(|&id| s.game().characteristics(id).is_creature())
        .count();
    activate(&mut s, ajani, 1);
    settle(&mut s);
    // Cadet trigger resolved before -2, so creatures_before + 1 creatures are in play.
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        creatures_before + 1
    );

    // -3 deals 4 damage to each creature EXCEPT tokens you control:
    // own nontoken creature dies, opponent's token and nontoken die, own Cadet tokens survive!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let opp_nontoken = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let opp_token = s
        .game_mut()
        .create_token("token.cadet", PlayerId(1))
        .unwrap();
    let own_cadets_before = s.battlefield_permanents_named(0, "Cadet").len();
    activate(&mut s, ajani, 2);
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "own nontoken takes 4"
    );
    assert!(
        s.game().state.permanents[opp_nontoken].is_none(),
        "opponent nontoken takes 4"
    );
    assert!(
        s.game().state.permanents[opp_token].is_none(),
        "opponent token takes 4"
    );
    assert_eq!(
        s.battlefield_permanents_named(0, "Cadet").len(),
        own_cadets_before + 1,
        "own tokens are exempt from -3"
    );
}

#[test]
fn garruk_curse_breaker_loyalty_abilities() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, five_color_setup, set_counters},
        inspect::{keywords, tapped},
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::Action,
        flow::{combat::AttackTarget, turn::StepKind},
        state::{
            card::Keyword, game_object::PlayerId, permanent::CounterKind, target::Target,
            zone::ZoneType,
        },
    };

    // Trigger: power >= 4 creature entering draws a card; power < 4 does not.
    // -3 creates a 4/4 green Beast with trample, which triggers Garruk's draw!
    let mut s = five_color_setup(&[
        "Garruk, Curse Breaker",
        "Gray Ogre",
        "Plains",
        "Ajani, Caller of the Pride",
    ]);
    let garruk = enter_battlefield(&mut s, "Garruk, Curse Breaker");
    let hand0 = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand0,
        "2/2 does not trigger power >= 4 draw"
    );
    activate(&mut s, garruk, 1); // -3 Beast
    settle(&mut s);
    let beasts = s.battlefield_permanents_named(0, "Beast Token");
    assert_eq!(beasts.len(), 1);
    assert!(keywords(&s, beasts[0]).has(Keyword::Trample));
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand0 + 1,
        "4/4 Beast triggers Garruk draw"
    );

    // +2 untaps up to two target lands.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let land1 = s.force_permanent_on_battlefield(0, "Plains");
    let land2 = s.force_permanent_on_battlefield(0, "Plains");
    s.game_mut().state.permanents[land1]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().state.permanents[land2]
        .as_mut()
        .unwrap()
        .tapped = true;
    activate(&mut s, garruk, 0);
    assert!(s.choose_target(Target::Permanent(land1)));
    assert!(s.choose_target(Target::Permanent(land2)));
    settle(&mut s);
    assert!(!tapped(&s, land1) && !tapped(&s, land2));

    // -4: until your next turn, whenever one or more creatures attack an opponent,
    // ONLY those attacking the opponent (not an opponent's planeswalker) get +2/+2 and trample until EOT.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, garruk, CounterKind::Loyalty, 6);
    let opp_pw = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 4);
    let opp_pw_obj = s.game().permanent_object(opp_pw).unwrap();
    let other_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, other_ogre);
    activate(&mut s, garruk, 2); // -4
    settle(&mut s);
    s.advance_to_step(StepKind::DeclareAttackers);
    // Attack opponent with ogre, attack opponent's planeswalker with other_ogre, decline any other creatures.
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::DeclareAttacker {
        let offered = match s.action_space().actions[0] {
            Action::DeclareAttacker { permanent, .. } => permanent,
            _ => unreachable!(),
        };
        if offered == ogre {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Player(p)), .. } if *permanent == ogre && *p == PlayerId(1)),
            );
        } else if offered == other_ogre {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == other_ogre && *obj == opp_pw_obj),
            );
        } else {
            choose(&mut s, |a| {
                matches!(a, Action::DeclareAttacker { attack: None, .. })
            });
        }
    }
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (4, 4),
        "attacker at opponent gets +2/+2"
    );
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert_eq!(
        s.game().characteristics(other_ogre).pt(),
        (2, 2),
        "attacker at opponent's planeswalker does not trigger -4"
    );
    assert!(!keywords(&s, other_ogre).has(Keyword::Trample));

    // On your next turn, the delayed trigger has expired.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with_group(&mut s, &[ogre, other_ogre]);
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(ogre).pt(),
        (2, 2),
        "-4 expired at your next turn"
    );
}

#[test]
fn tinybones_pocket_nuisance_one_trigger_per_discard_batch() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, force_new_card_in_hand, set_counters},
        inspect::zone_of,
        play::{activate, fork_selecting, pass_until, select_card, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
            observation_encoder::ObservationEncoderConfig,
            observation_layout::turn_state,
            observation_rows::InputRows,
        },
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&[
        "Tinybones, Pocket Nuisance",
        "Garruk, Veiled Butcher",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let opponent = PlayerId(1);
    let entering_discard = force_new_card_in_hand(&mut s, 1, "Plains");
    enter_battlefield(&mut s, "Tinybones, Pocket Nuisance");
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, entering_discard);
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 19, "ETB discard triggers");

    let garruk = enter_battlefield(&mut s, "Garruk, Veiled Butcher");
    set_counters(&mut s, garruk, CounterKind::Loyalty, 6);
    let first = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    let land = force_new_card_in_hand(&mut s, 1, "Mountain");
    let drawn = s.game().state.turn.history[0].cards_drawn;
    activate(&mut s, garruk, 2);
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, first);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Hand));
    assert_eq!(s.game().state.turn.history[1].cards_discarded, 1);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::SelectCard { object, .. } if *object == first)));
    assert!(
        s.game().continuation_frames(opponent).len()
            > s.game().continuation_frames(PlayerId(0)).len()
    );

    let mut alternate = fork_selecting(&s, land);
    settle(&mut alternate);
    assert_eq!(
        alternate.game().state.turn.history[0].cards_drawn,
        drawn + 1
    );
    assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, first), Some(ZoneType::Hand));
    select_card(&mut s, second);
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, drawn);
    assert_eq!(s.game().state.players[1].life, 18, "two cards, one trigger");
    for viewer in [PlayerId(0), opponent] {
        let obs = Observation::for_player(s.game(), viewer);
        let rows = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
        assert_eq!(
            rows.rows("player_turn_state")[usize::from(viewer != opponent)]
                [turn_state::CARDS_DISCARDED],
            3.0,
        );
    }
}

#[test]
fn tinybones_pocket_nuisance_counts_cleanup_as_one_event() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::{select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Tinybones, Pocket Nuisance", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    for _ in 0..7 {
        force_new_card_in_hand(&mut s, 0, "Plains");
    }
    s.advance_until(
        |scenario| scenario.action_space().kind == ActionSpaceKind::Discard,
        "expected cleanup discard".into(),
    );
    assert_eq!(s.game().state.turn.current_step_kind(), StepKind::Cleanup);
    select_card(&mut s, first);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Hand));
    select_card(&mut s, second);
    settle(&mut s);
    assert_eq!(s.game().state.players[1].life, 19);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 2);
    assert_eq!(s.game().state.zones.size(ZoneType::Hand, PlayerId(0)), 7);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 0);
}

#[test]
fn jiang_yanggu_alone_and_titanbones_towering_heart_use_committed_discards() {
    use crate::support::{
        game::{
            clear_hand, clear_summoning_sickness, five_color_setup, force_new_card_in_hand,
            set_counters,
        },
        inspect::{counters_of, now, zone_of},
        play::{cast, choose, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::{combat::AttackTarget, turn::StepKind},
        state::{
            card::{GraveyardMover, Redirect, ReplacementEffect},
            game_object::PlayerId,
            permanent::CounterKind,
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&[
        "Jiang Yanggu, Alone",
        "Titanbones, Towering Heart",
        "Tinybones, Pocket Nuisance",
        "Dryad Militant",
        "Gray Ogre",
        "Hill Giant",
        "Ajani, Caller of the Pride",
        "Seize the Spoils",
    ]);
    s.force_permanent_on_battlefield(0, "Jiang Yanggu, Alone");
    s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
    let titan = s.force_permanent_on_battlefield(0, "Titanbones, Towering Heart");
    let dryad = s.force_permanent_on_battlefield(1, "Dryad Militant");
    let dryad = s.game().permanent_object(dryad).unwrap();
    s.game_mut().state[dryad].replacement_effects = vec![ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::Matching(CardPredicate::creature()),
        to: Redirect::Exile,
    }];
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let walker = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker = s.game().permanent_object(walker).unwrap();
    // A paid discard is included in the turn total before Jiang Yanggu triggers.
    let cost = force_new_card_in_hand(&mut s, 0, "Plains");
    cast(&mut s, "Seize the Spoils");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    select_card(&mut s, cost);
    settle(&mut s);
    let discarded_titan = force_new_card_in_hand(&mut s, 0, "Titanbones, Towering Heart");
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
    let draws = s.game().state.turn.history[0].cards_drawn;

    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, giant);
    s.advance_to_step(StepKind::DeclareAttackers);
    for (giant_target, has_hand) in [
        (AttackTarget::Permanent(walker), true),
        (AttackTarget::Permanent(walker), false),
        (AttackTarget::Player(PlayerId(1)), true),
    ] {
        let mut line = s.clone();
        if !has_hand {
            clear_hand(&mut line, 0);
        }
        while line.action_space().kind == ActionSpaceKind::DeclareAttacker {
            choose(&mut line, |action| {
                matches!(action, Action::DeclareAttacker { permanent, attack, .. }
                if *attack == match *permanent {
                    id if id == ogre => Some(AttackTarget::Player(PlayerId(1))),
                    id if id == giant => Some(giant_target),
                    _ => None,
                })
            });
        }
        if giant_target == AttackTarget::Player(PlayerId(1)) {
            assert!(line.game().state.stack_objects.is_empty());
            continue;
        }
        if has_hand {
            pass_until(&mut line, ActionSpaceKind::Discard);
            select_card(&mut line, discarded_titan);
        }
        settle(&mut line);
        if has_hand {
            assert_eq!(
                zone_of(&line, now(&line, discarded_titan)),
                Some(ZoneType::Exile)
            );
        }
        let turns_discards = 1 + u32::from(has_hand);
        assert_eq!(line.game().state.turn.history[0].cards_drawn, draws + 1);
        assert_eq!(
            line.game().state.turn.history[0].cards_discarded,
            turns_discards
        );
        assert_eq!(
            line.game().state.players[0].life,
            20 + 3 * i32::from(has_hand)
        );
        assert_eq!(line.game().state.players[1].life, 19 - i32::from(has_hand));
        for (permanent, counters) in [
            (ogre, turns_discards as i32),
            (giant, 0),
            (titan, 2 * i32::from(has_hand)),
        ] {
            assert_eq!(
                counters_of(&line, permanent, CounterKind::PlusOnePlusOne),
                counters
            );
        }
    }
}

/// A discarded card sees only its own discard, through its hand abilities
/// (CR 113.6m, 603.10a): its battlefield abilities stay silent as it lands
/// in the graveyard. Battlefield discard watchers read the card's
/// characteristics, one card at a time or as a batch.
#[test]
fn titanbones_discard_trigger_is_one_discard_event_by_subject() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{now, zone_of},
        play::{cast, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::{Ability, Actor, Effect, Per, TriggerCondition, TriggerSubject},
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };
    let watcher = |per: Per, life: i32| Ability::Triggered {
        condition: TriggerCondition::Discards {
            who: Actor::You,
            per,
            card: TriggerSubject::any(CardPredicate::creature()),
        },
        intervening_if: None,
        effects: vec![Effect::gain_life(life)],
    };
    let mut s = five_color_setup(&[
        "Titanbones, Towering Heart",
        "Gray Ogre",
        "Seize the Spoils",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = s.game().permanent_object(ogre).unwrap();
    s.game_mut().state[ogre].abilities = vec![watcher(Per::Object, 5), watcher(Per::Batch, 7)];
    let titan = force_new_card_in_hand(&mut s, 0, "Titanbones, Towering Heart");
    s.game_mut().state[titan]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::PutIntoGraveyard {
                whose: Actor::You,
                predicate: CardPredicate::default(),
                except_from: None,
            },
            intervening_if: None,
            effects: vec![Effect::gain_life(100)],
        });
    let plains = force_new_card_in_hand(&mut s, 0, "Plains");

    for (discarded, gained) in [(titan, 3 + 5 + 7), (plains, 0)] {
        let mut line = s.clone();
        cast(&mut line, "Seize the Spoils");
        assert_eq!(line.action_space().kind, ActionSpaceKind::Discard);
        select_card(&mut line, discarded);
        settle(&mut line);
        assert_eq!(
            zone_of(&line, now(&line, discarded)),
            Some(ZoneType::Graveyard)
        );
        assert_eq!(line.game().state.players[0].life, 20 + gained);
    }
}

/// "Whenever you discard one or more creature cards" fires once per batch
/// with a creature in it, counts only those creatures ("that much") and
/// remembers only them (CR 603.2c).
#[test]
fn discard_batch_trigger_binds_only_matching_cards() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{now, zone_of},
        play::{select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::{
                Ability, Actor, Effect, EffectValue, ObjectSelector, Per, TriggerCondition,
                TriggerSubject,
            },
            game_object::PlayerId,
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let watcher = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let watcher = s.game().permanent_object(watcher).unwrap();
    s.game_mut().state[watcher].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::Discards {
            who: Actor::You,
            per: Per::Batch,
            card: TriggerSubject::any(CardPredicate::creature()),
        },
        intervening_if: None,
        effects: vec![
            Effect::gain_life(EffectValue::TriggeringAmount),
            Effect::return_to_hand(ObjectSelector::Remembered),
        ],
    }];
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    let lands: Vec<_> = (0..8)
        .map(|_| force_new_card_in_hand(&mut s, 0, "Plains"))
        .collect();
    s.advance_until(
        |scenario| scenario.action_space().kind == ActionSpaceKind::Discard,
        "expected cleanup discard".into(),
    );

    let mut mixed = s.clone();
    select_card(&mut mixed, giant);
    select_card(&mut mixed, lands[0]);
    settle(&mut mixed);
    assert_eq!(mixed.game().state.players[0].life, 21, "one creature");
    assert_eq!(zone_of(&mixed, now(&mixed, giant)), Some(ZoneType::Hand));
    assert_eq!(
        zone_of(&mixed, now(&mixed, lands[0])),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(mixed.game().state.turn.history[0].cards_discarded, 2);

    let mut lands_only = s.clone();
    select_card(&mut lands_only, lands[0]);
    select_card(&mut lands_only, lands[1]);
    settle(&mut lands_only);
    assert_eq!(lands_only.game().state.players[0].life, 20, "no creature");
    assert_eq!(
        lands_only
            .game()
            .state
            .zones
            .size(ZoneType::Graveyard, PlayerId(0)),
        2
    );
}

#[test]
fn garruk_veiled_butcher_loyalty_abilities() {
    use crate::support::{
        game::{
            clear_hand, enter_battlefield, five_color_setup, force_new_card_in_hand, set_counters,
        },
        inspect::{card_of, now, zone_of},
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind, target::Target, zone::ZoneType},
    };

    // Static replacement: if an opponent's creature would die, exile it instead.
    // +2: up to one target creature gets -4/-1 until your next turn.
    let mut s = five_color_setup(&[
        "Garruk, Veiled Butcher",
        "Hill Giant",
        "Gray Ogre",
        "Plains",
    ]);
    let garruk = enter_battlefield(&mut s, "Garruk, Veiled Butcher");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    activate(&mut s, garruk, 0); // +2
    assert!(s.choose_target(Target::Permanent(opp_giant)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(opp_giant).pt(), (-1, 2));
    // Still shrunk during opponent's turn.
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(opp_giant).pt(), (-1, 2));
    // Wears off when your next turn begins.
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().characteristics(opp_giant).pt(), (3, 3));

    // -2: each player sacrifices a creature; Beast only if YOU sacrificed one.
    // First, with NO creature on seat 0: opponent sacrifices opp_giant (exiled by Garruk's static!), seat 0 gets NO Beast.
    let opp_giant_obj = card_of(&s, opp_giant);
    activate(&mut s, garruk, 1); // -2
    settle(&mut s);
    assert!(s.game().state.permanents[opp_giant].is_none());
    assert_eq!(
        zone_of(&s, now(&s, opp_giant_obj)),
        Some(ZoneType::Exile),
        "Garruk's static exiles opponent's dying creature"
    );
    assert!(
        s.battlefield_permanents_named(0, "Beast Token").is_empty(),
        "no Beast when you didn't sacrifice a creature"
    );

    // Next turn, seat 0 DOES have a creature to sacrifice -> creates 4/4 Beast (and own creature goes to graveyard, not exile).
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let own_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let own_ogre_obj = card_of(&s, own_ogre);
    activate(&mut s, garruk, 1);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, now(&s, own_ogre_obj)),
        Some(ZoneType::Graveyard),
        "Garruk's static only exiles opponents' creatures"
    );
    assert_eq!(s.battlefield_permanents_named(0, "Beast Token").len(), 1);

    // -3: each opponent discards 2 cards; draw a card unless they discarded 2 nonland cards.
    // Case A: opponent discards 2 nonlands -> 0 draws.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, garruk, CounterKind::Loyalty, 6);
    clear_hand(&mut s, 1);
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    force_new_card_in_hand(&mut s, 1, "Hill Giant");
    let hand_before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    activate(&mut s, garruk, 2);
    while s.action_space().kind == ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    }
    while matches!(
        s.action_space().kind,
        ActionSpaceKind::Discard | ActionSpaceKind::LookAndSelect
    ) {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand_before,
        "2 nonlands discarded -> no draw"
    );

    // Case B: opponent discards 1 land + 1 nonland -> 1 draw!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, garruk, CounterKind::Loyalty, 6);
    clear_hand(&mut s, 1);
    force_new_card_in_hand(&mut s, 1, "Plains");
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let hand_before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    activate(&mut s, garruk, 2);
    while s.action_space().kind == ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    }
    while matches!(
        s.action_space().kind,
        ActionSpaceKind::Discard | ActionSpaceKind::LookAndSelect
    ) {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand_before + 1,
        "1 land + 1 nonland discarded -> draw 1"
    );
}

#[test]
fn jace_reality_sculptor_loyalty_abilities() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, five_color_setup, set_counters},
        inspect::{counters_of, has_action},
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::Action,
        flow::{combat::AttackTarget, turn::StepKind},
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };

    // +1: Empower Jace X where X = Islands you control.
    let mut s = five_color_setup(&["Jace, Reality Sculptor", "Island", "Hill Giant"]);
    let jace = enter_battlefield(&mut s, "Jace, Reality Sculptor");
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    activate(&mut s, jace, 0); // +1
    settle(&mut s);
    let jace_tokens = s.battlefield_permanents_named(0, "Jace Token");
    assert_eq!(jace_tokens.len(), 1);
    assert_eq!(
        counters_of(&s, jace_tokens[0], CounterKind::Loyalty),
        3,
        "empowered by 3 Islands"
    );
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 6);

    // -3: until your next turn, whenever a creature attacks you or a planeswalker you control, -5/-0 until EOT.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let opp_a = s.force_permanent_on_battlefield(1, "Hill Giant");
    let opp_b = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, opp_a);
    clear_summoning_sickness(&mut s, opp_b);
    let jace_obj = s.game().permanent_object(jace).unwrap();
    activate(&mut s, jace, 1); // -3
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    // Attack seat 0 with opp_a and Jace with opp_b.
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::DeclareAttacker {
        let offered = match s.action_space().actions[0] {
            Action::DeclareAttacker { permanent, .. } => permanent,
            _ => unreachable!(),
        };
        if offered == opp_a {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Player(p)), .. } if *permanent == opp_a && *p == PlayerId(0)),
            );
        } else if offered == opp_b {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == opp_b && *obj == jace_obj),
            );
        } else {
            choose(&mut s, |a| {
                matches!(a, Action::DeclareAttacker { attack: None, .. })
            });
        }
    }
    settle(&mut s);
    assert_eq!(
        s.game().characteristics(opp_a).pt(),
        (-2, 3),
        "attacking you gets -5/-0"
    );
    assert_eq!(
        s.game().characteristics(opp_b).pt(),
        (-2, 3),
        "attacking your planeswalker gets -5/-0"
    );

    // 0: gated on >= 25 loyalty across Jaces you control; exiles all but bottom card of opponent's library.
    s.advance_to_active_step(0, StepKind::Main);
    set_counters(&mut s, jace, CounterKind::Loyalty, 12);
    set_counters(&mut s, jace_tokens[0], CounterKind::Loyalty, 12);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !has_action(
            &s,
            |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 2, .. } if *permanent == jace)
        ),
        "24 total Jace loyalty is not enough for 0 ability"
    );
    set_counters(&mut s, jace_tokens[0], CounterKind::Loyalty, 13);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        has_action(
            &s,
            |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 2, .. } if *permanent == jace)
        ),
        "25 total Jace loyalty unlocks 0 ability"
    );
    let opp_lib_before = s.game().state.zones.size(ZoneType::Library, PlayerId(1));
    assert!(opp_lib_before > 1);
    let bottom_card = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(1))
        .iter()
        .next()
        .unwrap();
    activate(&mut s, jace, 2); // 0
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Library, PlayerId(1)),
        1,
        "only the bottom card remains"
    );
    assert_eq!(
        *s.game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(1))
            .iter()
            .next()
            .unwrap(),
        bottom_card,
        "exact bottom card was preserved"
    );
    assert_eq!(
        s.game().state.zones.size(ZoneType::Exile, PlayerId(1)),
        opp_lib_before - 1
    );
}

// ---------------------------------------------------------------------------
// Slice 8: Adjacent planeswalker-aware composition (28 cards) + integrated
// synergy checks.
// ---------------------------------------------------------------------------

fn auto_setup(names: &[&str]) -> crate::support::game::Scenario {
    let mut s = crate::support::game::five_color_setup(names);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    s.set_player_mana_pool(
        0,
        "CCCCCCCCCCCCCCCCWWWWWWWWUUUUUUUUBBBBBBBBRRRRRRRRGGGGGGGG",
    );
    s.set_player_mana_pool(
        1,
        "CCCCCCCCCCCCCCCCWWWWWWWWUUUUUUUUBBBBBBBBRRRRRRRRGGGGGGGG",
    );
    s
}

fn place_pw(
    s: &mut crate::support::game::Scenario,
    seat: usize,
    name: &str,
) -> managym::state::game_object::PermanentId {
    crate::support::game::put_onto_battlefield(s, seat, name)
}

#[test]
fn teyo_lightshield_expert_grants_hexproof_and_counters() {
    use crate::support::{
        game::{force_new_card_in_hand, until_end_of_turn},
        inspect::counters_of,
        play::{cast_card, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::Keyword, effect::Modification, permanent::CounterKind, target::Target,
            zone::ZoneType,
        },
    };

    let mut s = auto_setup(&[
        "Teyo, Lightshield Expert",
        "Hill Giant",
        "Ajani Resolute",
        "Plains",
    ]);
    // 1. Target creature -> hexproof + +1/+1 counter (no loyalty).
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let teyo1 = force_new_card_in_hand(&mut s, 0, "Teyo, Lightshield Expert");
    cast_card(&mut s, teyo1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(giant)
        .keywords
        .has(Keyword::Hexproof));
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, giant, CounterKind::Loyalty), 0);

    // 2. Target planeswalker -> hexproof + loyalty counter (no +1/+1).
    let ajani = place_pw(&mut s, 0, "Ajani Resolute");
    let teyo_old = s.battlefield_permanents_named(0, "Teyo, Lightshield Expert")[0];
    let teyo_old_obj = s.game().permanent_object(teyo_old).unwrap();
    s.game_mut().move_object(teyo_old_obj, ZoneType::Graveyard);
    let teyo2 = force_new_card_in_hand(&mut s, 0, "Teyo, Lightshield Expert");
    cast_card(&mut s, teyo2);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ajani)));
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(ajani)
        .keywords
        .has(Keyword::Hexproof));
    assert_eq!(counters_of(&s, ajani, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 3);

    // 3. Target dual-type planeswalker creature -> BOTH counters + hexproof!
    until_end_of_turn(&mut s, ajani, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        ajani,
        Modification::SetBasePt {
            power: Some(3),
            toughness: Some(3),
        },
    );
    let teyo_old = s.battlefield_permanents_named(0, "Teyo, Lightshield Expert")[0];
    let teyo_old_obj = s.game().permanent_object(teyo_old).unwrap();
    s.game_mut().move_object(teyo_old_obj, ZoneType::Graveyard);
    let teyo3 = force_new_card_in_hand(&mut s, 0, "Teyo, Lightshield Expert");
    cast_card(&mut s, teyo3);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ajani)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ajani, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 4);
}

#[test]
fn teyo_diamondblade_mage_grants_deathtouch_and_counters() {
    use crate::support::{
        game::{force_new_card_in_hand, until_end_of_turn},
        inspect::counters_of,
        play::{cast_card, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, effect::Modification, permanent::CounterKind, target::Target},
    };

    let mut s = auto_setup(&["Teyo, Diamondblade Mage", "Ajani Resolute"]);
    let ajani = place_pw(&mut s, 0, "Ajani Resolute");
    until_end_of_turn(&mut s, ajani, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        ajani,
        Modification::SetBasePt {
            power: Some(3),
            toughness: Some(3),
        },
    );
    let teyo = force_new_card_in_hand(&mut s, 0, "Teyo, Diamondblade Mage");
    cast_card(&mut s, teyo);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ajani)));
    settle(&mut s);
    assert!(s
        .game()
        .characteristics(ajani)
        .keywords
        .has(Keyword::Deathtouch));
    assert_eq!(counters_of(&s, ajani, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 3);
}

#[test]
fn your_fate_ends_here_destroys_mv3_plus_and_surveils() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::has_action,
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&[
        "Your Fate Ends Here",
        "Teyo, Lightshield Expert",
        "Chandra, Torch of Defiance",
        "Plains",
    ]);
    let mv2 = s.force_permanent_on_battlefield(1, "Teyo, Lightshield Expert");
    let mv4_pw = place_pw(&mut s, 1, "Chandra, Torch of Defiance");
    let spell = force_new_card_in_hand(&mut s, 0, "Your Fate Ends Here");
    cast_card(&mut s, spell);
    assert!(
        !has_action(
            &s,
            |a| matches!(a, Action::ChooseTarget { target, .. } if *target == Target::Permanent(mv2))
        ),
        "MV 2 creature is not a legal target"
    );
    assert!(s.choose_target(Target::Permanent(mv4_pw)));
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // Surveil 1: put top card into graveyard.
    let gy_before = s.game().state.zones.size(ZoneType::Graveyard, PlayerId(0));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[mv4_pw].is_none());
    assert_eq!(
        s.game().state.zones.size(ZoneType::Graveyard, PlayerId(0)),
        gy_before + 2, // spell itself + surveiled card
    );
}

#[test]
fn terminal_criticism_destroys_blue_or_red_and_gains_life() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::has_action,
        play::{cast_card, settle},
    };
    use managym::{agent::action::Action, state::target::Target};

    let mut s = auto_setup(&[
        "Terminal Criticism",
        "Teyo, Lightshield Expert",
        "Chandra, Torch of Defiance",
    ]);
    let white_creature = s.force_permanent_on_battlefield(1, "Teyo, Lightshield Expert");
    let red_pw = place_pw(&mut s, 1, "Chandra, Torch of Defiance");
    let life_before = s.game().state.players[0].life;
    let spell = force_new_card_in_hand(&mut s, 0, "Terminal Criticism");
    cast_card(&mut s, spell);
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ChooseTarget { target, .. } if *target == Target::Permanent(white_creature))
    ));
    assert!(s.choose_target(Target::Permanent(red_pw)));
    settle(&mut s);
    assert!(s.game().state.permanents[red_pw].is_none());
    assert_eq!(s.game().state.players[0].life, life_before + 1);
}

#[test]
fn refute_destiny_exiles_green_or_blue_and_surveils() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, has_action, now, zone_of},
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&["Refute Destiny", "Hill Giant", "Vivien Reid", "Plains"]);
    let red = s.force_permanent_on_battlefield(1, "Hill Giant");
    let green_pw = place_pw(&mut s, 1, "Vivien Reid");
    let green_obj = card_of(&s, green_pw);
    let spell = force_new_card_in_hand(&mut s, 0, "Refute Destiny");
    cast_card(&mut s, spell);
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ChooseTarget { target, .. } if *target == Target::Permanent(red))
    ));
    assert!(s.choose_target(Target::Permanent(green_pw)));
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, green_obj)), Some(ZoneType::Exile));
}

#[test]
fn extended_absence_exiles_and_drains() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, now, zone_of},
        play::{cast_card, settle},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let mut s = auto_setup(&["Extended Absence", "Ajani Resolute"]);
    let pw = place_pw(&mut s, 1, "Ajani Resolute");
    let pw_obj = card_of(&s, pw);
    let my_life = s.game().state.players[0].life;
    let opp_life = s.game().state.players[1].life;
    let spell = force_new_card_in_hand(&mut s, 0, "Extended Absence");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(pw)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, pw_obj)), Some(ZoneType::Exile));
    assert_eq!(s.game().state.players[0].life, my_life + 1);
    assert_eq!(s.game().state.players[1].life, opp_life - 1);
}

#[test]
fn fulminous_forte_modes() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::{cast_card, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, target::Target},
    };

    let mut s = auto_setup(&["Fulminous Forte", "Hill Giant", "Vivien Reid"]);
    let own_pw = place_pw(&mut s, 0, "Vivien Reid");
    set_counters(&mut s, own_pw, CounterKind::Loyalty, 5);
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 6);
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    // Mode 0: 1 damage to each creature and planeswalker opponents control (not own).
    let spell1 = force_new_card_in_hand(&mut s, 0, "Fulminous Forte");
    cast_card(&mut s, spell1);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, own_pw, CounterKind::Loyalty), 5);
    assert_eq!(counters_of(&s, opp_pw, CounterKind::Loyalty), 5);
    assert_eq!(
        s.game().state.permanents[opp_giant]
            .as_ref()
            .unwrap()
            .damage,
        1
    );

    // Mode 1: 5 damage to target planeswalker -> lethal 0 loyalty.
    let spell2 = force_new_card_in_hand(&mut s, 0, "Fulminous Forte");
    cast_card(&mut s, spell2);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    settle(&mut s);
    assert!(s.game().state.permanents[opp_pw].is_none());
}

#[test]
fn essence_burn_deals_five_and_exiles_on_death() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::{card_of, has_action, now, zone_of},
        play::{cast_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&["Essence Burn", "Hill Giant", "Vivien Reid"]);
    let red = s.force_permanent_on_battlefield(1, "Hill Giant");
    let green_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, green_pw, CounterKind::Loyalty, 5);
    let pw_obj = card_of(&s, green_pw);
    let spell = force_new_card_in_hand(&mut s, 0, "Essence Burn");
    cast_card(&mut s, spell);
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ChooseTarget { target, .. } if *target == Target::Permanent(red))
    ));
    assert!(s.choose_target(Target::Permanent(green_pw)));
    settle(&mut s);
    assert!(s.game().state.permanents[green_pw].is_none());
    assert_eq!(
        zone_of(&s, now(&s, pw_obj)),
        Some(ZoneType::Exile),
        "dying to Essence Burn exiles the planeswalker instead"
    );
}

#[test]
fn wrath_of_the_bloodmane_cost_reduction_and_damage() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::{cast_card, castable, settle},
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, target::Target};

    let mut s = five_color_unfunded_setup(&[
        "Wrath of the Bloodmane",
        "Teyo, Lightshield Expert",
        "Vivien Reid",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 5);
    let spell = force_new_card_in_hand(&mut s, 0, "Wrath of the Bloodmane");
    s.set_player_mana_pool(0, "1R");
    assert!(
        !castable(&mut s, spell),
        "costs {{2}}{{R}} without a legendary creature"
    );
    s.force_permanent_on_battlefield(0, "Teyo, Lightshield Expert");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        castable(&mut s, spell),
        "costs {{1}}{{R}} with a legendary creature"
    );
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    settle(&mut s);
    assert_eq!(counters_of(&s, opp_pw, CounterKind::Loyalty), 1);
}

#[test]
fn silence_the_echo_sacrifice_or_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::card_of,
        play::{cast_card, choose, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, target::Target},
    };

    // Path 1: sacrifice a planeswalker + pay {1}{B}.
    let mut s = five_color_unfunded_setup(&["Silence the Echo", "Ajani Resolute", "Vivien Reid"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let own_pw = place_pw(&mut s, 0, "Ajani Resolute");
    let own_pw_card = card_of(&s, own_pw);
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    s.set_player_mana_pool(0, "1B");
    let spell = force_new_card_in_hand(&mut s, 0, "Silence the Echo");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    select_card(&mut s, own_pw_card);
    settle(&mut s);
    assert!(s.game().state.permanents[own_pw].is_none());
    assert!(s.game().state.permanents[opp_pw].is_none());

    // Path 2: pay {4}{B} instead of sacrificing.
    let opp_pw2 = place_pw(&mut s, 1, "Vivien Reid");
    let own_pw2 = place_pw(&mut s, 0, "Ajani Resolute");
    s.set_player_mana_pool(0, "4B");
    let spell2 = force_new_card_in_hand(&mut s, 0, "Silence the Echo");
    cast_card(&mut s, spell2);
    assert!(s.choose_target(Target::Permanent(opp_pw2)));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[own_pw2].is_some());
    assert!(s.game().state.permanents[opp_pw2].is_none());
}

#[test]
fn break_under_pressure_sacrifices_tied_max_mv_and_gains_life() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::has_action,
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, target::Target},
    };

    let mut s = auto_setup(&[
        "Break Under Pressure",
        "Teyo, Lightshield Expert",
        "Hill Giant",
        "Chandra, Torch of Defiance",
    ]);
    let mv2 = s.force_permanent_on_battlefield(1, "Teyo, Lightshield Expert");
    let mv4_creature = s.force_permanent_on_battlefield(1, "Hill Giant");
    let mv4_pw = place_pw(&mut s, 1, "Chandra, Torch of Defiance");
    let mv2_obj = s.game().permanent_object(mv2).unwrap();
    let mv4_pw_obj = s.game().permanent_object(mv4_pw).unwrap();
    let life_before = s.game().state.players[0].life;

    let spell = force_new_card_in_hand(&mut s, 0, "Break Under Pressure");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // Opponent chooses among tied MV 4 permanents only (not MV 2).
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == mv2_obj)
    ));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == mv4_pw_obj),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[mv4_pw].is_none());
    assert!(s.game().state.permanents[mv4_creature].is_some());
    assert!(s.game().state.permanents[mv2].is_some());
    assert_eq!(s.game().state.players[0].life, life_before + 2);
}

#[test]
fn awaken_the_inferno_damage_counter_and_landcycling() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&[
        "Awaken the Inferno",
        "Hill Giant",
        "Vivien Reid",
        "Mountain",
    ]);
    let own_giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 7);

    // Cast: 6 damage to opp planeswalker + 1 +1/+1 counter on own creature.
    let spell = force_new_card_in_hand(&mut s, 0, "Awaken the Inferno");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    assert!(s.choose_target(Target::Permanent(own_giant)));
    settle(&mut s);
    assert_eq!(counters_of(&s, opp_pw, CounterKind::Loyalty), 1);
    assert_eq!(counters_of(&s, own_giant, CounterKind::PlusOnePlusOne), 1);

    // Basic landcycling {2} from hand searches for Mountain.
    let spell2 = force_new_card_in_hand(&mut s, 0, "Awaken the Inferno");
    let hand_before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == spell2),
    );
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand_before, // discarded 1, fetched 1 basic land
    );
}

#[test]
fn craftwork_crusher_etb_choose_two() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::{counters_of, has_action},
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&["Craftwork Crusher", "Vivien Reid", "Plains"]);
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 5);
    let hand_before = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));

    let crusher = force_new_card_in_hand(&mut s, 0, "Craftwork Crusher");
    cast_card(&mut s, crusher);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert!(
        !has_action(&s, |a| matches!(a, Action::Decline { .. })),
        "cannot decline before choosing two modes"
    );
    // Pick mode 2 (draw) first, then mode 0 (4 damage); still cannot decline after 1 mode.
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 2, .. }));
    assert!(
        !has_action(&s, |a| matches!(a, Action::Decline { .. })),
        "cannot decline with only one mode chosen"
    );
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    settle(&mut s);
    assert_eq!(counters_of(&s, opp_pw, CounterKind::Loyalty), 1);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand_before + 1,
    );
    assert!(s.battlefield_permanents_named(0, "Cadet").is_empty());
}

#[test]
fn compel_brutality_creature_and_planeswalker_modes() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::{cast_card, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, target::Target},
    };

    let mut s = auto_setup(&[
        "Compel Brutality",
        "Mabel, Bitter Recluse",
        "Hill Giant",
        "Vivien Reid",
    ]);
    let own_deathtouch = s.force_permanent_on_battlefield(0, "Mabel, Bitter Recluse");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");

    // Mode 0: Mabel (1/1 deathtouch) deals 1 damage to 3/3 Hill Giant -> deathtouch kills it!
    let spell1 = force_new_card_in_hand(&mut s, 0, "Compel Brutality");
    cast_card(&mut s, spell1);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(s.choose_target(Target::Permanent(own_deathtouch)));
    assert!(s.choose_target(Target::Permanent(opp_giant)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[opp_giant].is_none(),
        "source attribution preserves deathtouch on creature bite"
    );

    // Mode 1: own planeswalker with 4 loyalty deals 4 damage to opp planeswalker with 5 loyalty.
    let own_pw = place_pw(&mut s, 0, "Vivien Reid");
    set_counters(&mut s, own_pw, CounterKind::Loyalty, 4);
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 5);
    let spell2 = force_new_card_in_hand(&mut s, 0, "Compel Brutality");
    cast_card(&mut s, spell2);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert!(s.choose_target(Target::Permanent(own_pw)));
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    settle(&mut s);
    assert_eq!(counters_of(&s, opp_pw, CounterKind::Loyalty), 1);
}

#[test]
fn edgar_ancient_bloodlord_death_trigger_and_sacrifice_pump() {
    use crate::support::{
        inspect::counters_of,
        play::{activate, settle},
    };
    use managym::state::{card::Keyword, permanent::CounterKind};

    let mut s = auto_setup(&["Edgar, Ancient Bloodlord", "Ajani Resolute"]);
    let edgar = s.force_permanent_on_battlefield(0, "Edgar, Ancient Bloodlord");
    let pw = place_pw(&mut s, 0, "Ajani Resolute");
    let life_before = s.game().state.players[0].life;

    // {2}, Sacrifice another planeswalker -> +1/+1 counter + menace + death trigger gains 1 life.
    activate(&mut s, edgar, 0);
    settle(&mut s);
    assert!(s.game().state.permanents[pw].is_none());
    assert_eq!(counters_of(&s, edgar, CounterKind::PlusOnePlusOne), 1);
    assert!(s
        .game()
        .characteristics(edgar)
        .keywords
        .has(Keyword::Menace));
    assert_eq!(s.game().state.players[0].life, life_before + 1);
}

#[test]
fn liliana_the_faultless_entry_life_and_hexproof() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        play::{activate, cast_card, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{card::Keyword, target::Target},
    };

    let mut s = auto_setup(&["Liliana the Faultless", "Ajani Resolute", "Plains"]);
    let liliana = s.force_permanent_on_battlefield(0, "Liliana the Faultless");
    clear_summoning_sickness(&mut s, liliana);
    let life_before = s.game().state.players[0].life;
    let pw_card = force_new_card_in_hand(&mut s, 0, "Ajani Resolute");
    cast_card(&mut s, pw_card);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, life_before + 1);
    let pw = s.battlefield_permanents_named(0, "Ajani Resolute")[0];

    let discard_card = force_new_card_in_hand(&mut s, 0, "Plains");
    activate(&mut s, liliana, 0);
    assert!(s.choose_target(Target::Permanent(pw)));
    if s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == discard_card))
    {
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == discard_card),
        );
    }
    settle(&mut s);
    assert!(s.game().characteristics(pw).keywords.has(Keyword::Hexproof));
}

#[test]
fn liliana_the_repentant_entry_mill_and_exhaust() {
    use crate::support::{
        game::{force_new_card_in_hand, move_from_library},
        inspect::{counters_of, has_action},
        play::{activate, cast_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::PlayerId, permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&["Liliana the Repentant", "Ajani Resolute", "Plains"]);
    let liliana = s.force_permanent_on_battlefield(0, "Liliana the Repentant");
    let gy_before = s.game().state.zones.size(ZoneType::Graveyard, PlayerId(0));
    let pw_card = force_new_card_in_hand(&mut s, 0, "Ajani Resolute");
    cast_card(&mut s, pw_card);
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Graveyard, PlayerId(0)),
        gy_before + 2,
        "another planeswalker entering mills 2"
    );

    let gy_pw = move_from_library(&mut s, 0, "Ajani Resolute", ZoneType::Graveyard);
    let existing = s.battlefield_permanents_named(0, "Ajani Resolute")[0];
    let existing_obj = s.game().permanent_object(existing).unwrap();
    s.game_mut().move_object(existing_obj, ZoneType::Exile);

    activate(&mut s, liliana, 0);
    assert!(s.choose_target(Target::GraveyardCard(gy_pw)));
    settle(&mut s);
    let returned = s.battlefield_permanents_named(0, "Ajani Resolute");
    assert_eq!(returned.len(), 1);
    assert_eq!(counters_of(&s, returned[0], CounterKind::Loyalty), 2);
    assert_eq!(counters_of(&s, liliana, CounterKind::PlusOnePlusOne), 1);

    // Exhaust: cannot activate a second time.
    move_from_library(&mut s, 0, "Ajani Resolute", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == liliana)
    ));
}

#[test]
fn massacre_girl_most_wanted_death_drain_and_noncombat_growth() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::counters_of,
        play::{cast_card, settle},
    };
    use managym::state::{permanent::CounterKind, target::Target};

    let mut s = auto_setup(&[
        "Massacre Girl, Most Wanted",
        "Chandra, Torch of Defiance",
        "Your Fate Ends Here",
    ]);
    let mg = s.force_permanent_on_battlefield(0, "Massacre Girl, Most Wanted");
    let pw = place_pw(&mut s, 0, "Chandra, Torch of Defiance");
    let my_life = s.game().state.players[0].life;
    let opp_life = s.game().state.players[1].life;

    // Destroy own planeswalker so a real death event fires Massacre Girl's trigger.
    let kill = force_new_card_in_hand(&mut s, 0, "Your Fate Ends Here");
    cast_card(&mut s, kill);
    assert!(s.choose_target(Target::Permanent(pw)));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, my_life + 1);
    assert_eq!(s.game().state.players[1].life, opp_life - 1);
    assert_eq!(
        counters_of(&s, mg, CounterKind::PlusOnePlusOne),
        1,
        "noncombat damage to opponent grows Massacre Girl"
    );
}

#[test]
fn winter_tormented_loner_sacrifice_reflexive_and_graveyard_power() {
    use crate::support::{
        game::{force_new_card_in_hand, move_from_library},
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };

    let mut s = auto_setup(&[
        "Winter, Tormented Loner",
        "Ajani Resolute",
        "Hill Giant",
        "Plains",
    ]);
    let own_pw = place_pw(&mut s, 0, "Ajani Resolute");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    move_from_library(&mut s, 0, "Hill Giant", ZoneType::Graveyard);
    move_from_library(&mut s, 0, "Plains", ZoneType::Graveyard);

    let winter_card = force_new_card_in_hand(&mut s, 0, "Winter, Tormented Loner");
    cast_card(&mut s, winter_card);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // Choose own_pw to sacrifice.
    let own_pw_obj = s.game().permanent_object(own_pw).unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == own_pw_obj),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[own_pw].is_none());
    assert!(
        s.game().state.permanents[opp_giant].is_none(),
        "reflexive trigger forced opponent to sacrifice their creature"
    );
    let winter = s.battlefield_permanents_named(0, "Winter, Tormented Loner")[0];
    // Graveyard has 1 creature (Hill Giant) + 1 planeswalker (Ajani Resolute) + 1 land (ignored) => 2/3.
    assert_eq!(s.game().characteristics(winter).pt(), (2, 3));
}

#[test]
fn mabel_bitter_recluse_removes_up_to_three_counters() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&["Mabel, Bitter Recluse", "Ajani Resolute"]);
    let opp_pw = place_pw(&mut s, 1, "Ajani Resolute");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 3);

    // Remove all 3 loyalty counters -> SBA puts opp_pw into graveyard!
    let mabel = force_new_card_in_hand(&mut s, 0, "Mabel, Bitter Recluse");
    cast_card(&mut s, mabel);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    for _ in 0..3 {
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    }
    settle(&mut s);
    assert!(
        s.game().state.permanents[opp_pw].is_none(),
        "removing 3 loyalty counters sends planeswalker to graveyard via SBA"
    );

    // Partial removal: stop after removing 1 of 4 loyalty counters.
    let opp_pw2 = place_pw(&mut s, 1, "Ajani Resolute");
    set_counters(&mut s, opp_pw2, CounterKind::Loyalty, 4);
    let mabel_old = s.battlefield_permanents_named(0, "Mabel, Bitter Recluse")[0];
    let mabel_old_obj = s.game().permanent_object(mabel_old).unwrap();
    s.game_mut().move_object(mabel_old_obj, ZoneType::Graveyard);
    let mabel2 = force_new_card_in_hand(&mut s, 0, "Mabel, Bitter Recluse");
    cast_card(&mut s, mabel2);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(opp_pw2)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    let stop_mode = s.action_space().actions.len() - 1;
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == stop_mode),
    );
    settle(&mut s);
    assert_eq!(counters_of(&s, opp_pw2, CounterKind::Loyalty), 3);
}

#[test]
fn living_library_shuffles_into_owners_library() {
    use crate::support::{
        inspect::{card_of, now, zone_of},
        play::{activate, settle},
    };
    use managym::state::{game_object::PlayerId, target::Target, zone::ZoneType};

    let mut s = auto_setup(&["Living Library", "Ajani Resolute"]);
    let lib_creature = s.force_permanent_on_battlefield(0, "Living Library");
    let opp_pw = place_pw(&mut s, 1, "Ajani Resolute");
    let opp_pw_obj = card_of(&s, opp_pw);
    let opp_lib_before = s.game().state.zones.size(ZoneType::Library, PlayerId(1));

    activate(&mut s, lib_creature, 0);
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    settle(&mut s);
    assert!(s.game().state.permanents[lib_creature].is_none());
    assert!(s.game().state.permanents[opp_pw].is_none());
    assert_eq!(zone_of(&s, now(&s, opp_pw_obj)), Some(ZoneType::Library));
    assert_eq!(
        s.game().state.zones.size(ZoneType::Library, PlayerId(1)),
        opp_lib_before + 1
    );
}

#[test]
fn identity_echo_exiles_and_puts_revealed_onto_battlefield() {
    use crate::support::{
        inspect::{card_of, counters_of, now, zone_of},
        play::{activate, settle},
    };
    use managym::state::{
        game_object::PlayerId, permanent::CounterKind, target::Target, zone::ZoneType,
    };

    let mut s = auto_setup(&["Identity Echo", "Hill Giant", "Ajani Resolute", "Plains"]);
    let echo = s.force_permanent_on_battlefield(0, "Identity Echo");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_obj = card_of(&s, giant);
    // Arrange library top-to-bottom as: Plains, Plains, Ajani Resolute.
    let lib_objs: Vec<_> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .to_vec();
    let ajani_lib = lib_objs
        .iter()
        .copied()
        .find(|&o| s.game().state[o].name == "Ajani Resolute")
        .unwrap();
    let plains_libs: Vec<_> = lib_objs
        .iter()
        .copied()
        .filter(|&o| s.game().state[o].name == "Plains")
        .take(2)
        .collect();
    let top_idx = lib_objs.len() - 1;
    s.game_mut()
        .state
        .zones
        .reposition(ZoneType::Library, PlayerId(0), ajani_lib, top_idx);
    for p in plains_libs {
        s.game_mut()
            .state
            .zones
            .reposition(ZoneType::Library, PlayerId(0), p, top_idx);
    }

    activate(&mut s, echo, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, giant_obj)), Some(ZoneType::Exile));
    let pws = s.battlefield_permanents_named(0, "Ajani Resolute");
    assert_eq!(pws.len(), 1);
    assert_eq!(
        counters_of(&s, pws[0], CounterKind::Loyalty),
        2,
        "revealed planeswalker enters battlefield with starting loyalty"
    );
    // Empty hit is legal when library has only lands.
    let mut s2 = auto_setup(&["Identity Echo", "Hill Giant", "Plains"]);
    let echo2 = s2.force_permanent_on_battlefield(0, "Identity Echo");
    let giant2 = s2.force_permanent_on_battlefield(0, "Hill Giant");
    let to_exile: Vec<_> = s2
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .iter()
        .copied()
        .filter(|obj| s2.game().state[*obj].name != "Plains")
        .collect();
    for obj in to_exile {
        s2.game_mut().move_object(obj, ZoneType::Exile);
    }
    let lib_before = s2.game().state.zones.size(ZoneType::Library, PlayerId(0));
    activate(&mut s2, echo2, 0);
    assert!(s2.choose_target(Target::Permanent(giant2)));
    settle(&mut s2);
    assert!(s2.game().state.permanents[giant2].is_none());
    assert_eq!(
        s2.game().state.zones.size(ZoneType::Library, PlayerId(0)),
        lib_before
    );
}

#[test]
fn vindictive_triumph_exiles_and_returns_mv3_or_less() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, now, zone_of},
        play::{cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, target::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&[
        "Vindictive Triumph",
        "Teyo, Lightshield Expert",
        "Vivien Reid",
    ]);
    // Case 1: MV 5 planeswalker stays exiled.
    let mv5 = place_pw(&mut s, 1, "Vivien Reid");
    let mv5_obj = card_of(&s, mv5);
    let spell1 = force_new_card_in_hand(&mut s, 0, "Vindictive Triumph");
    cast_card(&mut s, spell1);
    assert!(s.choose_target(Target::Permanent(mv5)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, mv5_obj)), Some(ZoneType::Exile));

    // Case 2: MV 2 creature returns tapped under your control, then is exiled at next end step!
    let mv2 = s.force_permanent_on_battlefield(1, "Teyo, Lightshield Expert");
    let mv2_obj = card_of(&s, mv2);
    let spell2 = force_new_card_in_hand(&mut s, 0, "Vindictive Triumph");
    cast_card(&mut s, spell2);
    assert!(s.choose_target(Target::Permanent(mv2)));
    settle(&mut s);
    let stolen = s.battlefield_permanents_named(0, "Teyo, Lightshield Expert");
    assert_eq!(stolen.len(), 1);
    assert!(
        s.game().state.permanents[stolen[0]]
            .as_ref()
            .unwrap()
            .tapped
    );
    assert_eq!(
        s.game().state.permanents[stolen[0]]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(0)
    );
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Teyo, Lightshield Expert")
        .is_empty());
    assert_eq!(zone_of(&s, now(&s, mv2_obj)), Some(ZoneType::Exile));
}

#[test]
fn entrust_the_spark_sacrifices_and_fetches_planeswalker() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::counters_of,
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::permanent::CounterKind,
    };

    let mut s = auto_setup(&["Entrust the Spark", "Ajani Resolute", "Vivien Reid"]);
    let ajani = place_pw(&mut s, 0, "Ajani Resolute");
    let ajani_obj = s.game().permanent_object(ajani).unwrap();

    let spell = force_new_card_in_hand(&mut s, 0, "Entrust the Spark");
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // Choose to sacrifice Ajani.
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ajani_obj),
    );
    // Search library for Vivien Reid.
    let vivien_obj = s
        .action_space()
        .actions
        .iter()
        .find_map(|a| match a {
            Action::SelectCard { object, .. } if s.game().state[*object].name == "Vivien Reid" => {
                Some(*object)
            }
            _ => None,
        })
        .expect("Vivien Reid in search options");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == vivien_obj),
    );
    settle(&mut s);
    assert!(s.game().state.permanents[ajani].is_none());
    let viviens = s.battlefield_permanents_named(0, "Vivien Reid");
    assert_eq!(viviens.len(), 1);
    assert_eq!(counters_of(&s, viviens[0], CounterKind::Loyalty), 5);
}

#[test]
fn loyal_tutor_reveals_shuffles_and_puts_on_top() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = auto_setup(&["Loyal Tutor", "Vivien Reid", "Plains"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Loyal Tutor");
    cast_card(&mut s, spell);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let vivien_obj = s
        .action_space()
        .actions
        .iter()
        .find_map(|a| match a {
            Action::SelectCard { object, .. } if s.game().state[*object].name == "Vivien Reid" => {
                Some(*object)
            }
            _ => None,
        })
        .expect("Vivien Reid in search options");
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == vivien_obj),
    );
    settle(&mut s);
    let top = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .last()
        .unwrap();
    assert_eq!(s.game().state[top].name, "Vivien Reid");
    // Revealed from a search, then shuffled and put on top: the opponent
    // knows only that Vivien is on top.
    let definition = s.game().state[top].definition_id;
    let public = &s.game().state.players[0].known_library.public;
    assert_eq!(public.len(), 1, "{public:?}");
    assert_eq!(public.get(&0), Some(&definition));
}

#[test]
fn mind_meanderer_vigilance_with_jace_and_etb_fight() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, target::Target},
    };

    let mut s = auto_setup(&["Mind Meanderer", "Hill Giant", "Jace, Reality Sculptor"]);
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = force_new_card_in_hand(&mut s, 0, "Mind Meanderer");
    cast_card(&mut s, card);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(opp_giant)));
    settle(&mut s);

    let mm = s.battlefield_permanents_named(0, "Mind Meanderer")[0];
    assert!(
        s.game().state.permanents[opp_giant].is_none(),
        "4/4 Mind Meanderer killed 3/3 Hill Giant in fight"
    );
    assert_eq!(
        s.game().state.permanents[mm].as_ref().unwrap().damage,
        3,
        "Hill Giant dealt 3 damage back simultaneously"
    );
    assert!(
        !s.game()
            .characteristics(mm)
            .keywords
            .has(Keyword::Vigilance),
        "no vigilance without a Jace planeswalker"
    );
    place_pw(&mut s, 0, "Jace, Reality Sculptor");
    assert!(
        s.game()
            .characteristics(mm)
            .keywords
            .has(Keyword::Vigilance),
        "gains vigilance while controlling a Jace planeswalker"
    );
}

#[test]
fn lichs_relic_optional_pay_reflexive_and_equip() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{activate, cast_card, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::target::Target,
    };

    let mut s = auto_setup(&["Lich's Relic", "Ajani Resolute", "Hill Giant"]);
    let opp_pw = place_pw(&mut s, 1, "Ajani Resolute");
    let own_giant = s.force_permanent_on_battlefield(0, "Hill Giant");

    let relic_card = force_new_card_in_hand(&mut s, 0, "Lich's Relic");
    cast_card(&mut s, relic_card);
    while s.action_space().kind == ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    }
    // Pay {2} for the optional ETB payment -> reflexive trigger asks target!
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(opp_pw)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[opp_pw].is_none(),
        "reflexive trigger destroyed opponent's planeswalker"
    );

    // Equip to own Hill Giant -> gets +2/+1 (5/4).
    let relic = s.battlefield_permanents_named(0, "Lich's Relic")[0];
    activate(&mut s, relic, 0);
    assert!(s.choose_target(Target::Permanent(own_giant)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(own_giant).pt(), (5, 4));
}

#[test]
fn face_yourself_copies_creatures_with_haste_and_conditional_sacrifice() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::PlayerId, target::Target},
    };

    // Case 1: without a planeswalker, copies have haste and sacrifice at end step.
    let mut s = auto_setup(&["Face Yourself", "Hill Giant", "Ajani Resolute"]);
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = force_new_card_in_hand(&mut s, 0, "Face Yourself");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(copies.len(), 1);
    assert!(s
        .game()
        .characteristics(copies[0])
        .keywords
        .has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(
        s.battlefield_permanents_named(0, "Hill Giant").is_empty(),
        "sacrificed at end step without a planeswalker"
    );

    // Case 2: with a planeswalker, intervening-if is false and copy survives end step.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "5RR");
    place_pw(&mut s, 0, "Ajani Resolute");
    let spell2 = force_new_card_in_hand(&mut s, 0, "Face Yourself");
    cast_card(&mut s, spell2);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hill Giant").len(), 1);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Hill Giant").len(),
        1,
        "copy survives end step while you control a planeswalker"
    );
}

#[test]
fn face_yourself_projects_the_sacrifice_condition_through_resolution() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, resolve_top, settle},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        cards::{content_pack::default_content_pack, tokens::rules_tokens},
        flow::turn::StepKind,
        state::{
            ability::{Condition, Effect},
            card::CardType,
            game_object::PlayerId,
            permanent::CounterKind,
            predicate::CardPredicate,
            target::Target,
        },
    };

    let mut s = auto_setup(&["Face Yourself", "Darksteel Colossus"]);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Darksteel Colossus");
    }
    let spell = force_new_card_in_hand(&mut s, 0, "Face Yourself");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);

    let copies = s.battlefield_permanents_named(0, "Darksteel Colossus");
    assert_eq!(copies.len(), 2, "two copies give a trigger order choice");
    for copy in copies {
        // Finality and the Colossus's own replacement suspend the sacrifice.
        s.game_mut().state.permanents[copy]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::Finality, 1);
    }

    let program = vec![Effect::If {
        condition: Condition::not(Condition::ControlsAtLeast {
            distinct_names: false,
            count: 1,
            predicate: CardPredicate::card_type(CardType::Planeswalker),
        }),
        then: vec![Effect::sacrifice_this()],
        otherwise: Vec::new(),
    }];
    let expected = rules_tokens(&program, default_content_pack()).unwrap();
    let assert_program = |s: &crate::support::game::Scenario, kind, count| {
        let obs = Observation::for_player(s.game(), PlayerId(0));
        let frames: Vec<_> = obs.continuation.iter().filter(|f| f.kind == kind).collect();
        assert_eq!(frames.len(), count, "continuation kind {kind}");
        for frame in frames {
            assert_eq!(frame.program, expected, "continuation kind {kind}");
        }
    };

    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_program(&s, 7, 2); // Waiting triggers.

    s.step_action(0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_program(&s, 3, 2); // Stacked triggers.

    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_program(&s, 5, 1); // Suspended resolution.
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Darksteel Colossus")
        .is_empty());
}

// ---------------------------------------------------------------------------
// Integrated interaction checks (plan synergies)
// ---------------------------------------------------------------------------

#[test]
fn integrated_doubling_season_planeswalker_entry_cost_and_empower() {
    use crate::support::{
        inspect::counters_of,
        play::{activate, settle},
    };
    use managym::state::permanent::CounterKind;

    let mut s = auto_setup(&["Doubling Season", "Jace, Reality Sculptor", "Island"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    s.force_permanent_on_battlefield(0, "Island");
    // Entry doubled: printed 5 -> 10.
    let jace = place_pw(&mut s, 0, "Jace, Reality Sculptor");
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 10);
    // +1 cost NOT doubled -> 11; Empower Jace 1 creates two 0-loyalty Jace tokens,
    // puts 2 doubled loyalty on the chosen one, and SBA cleans up the 0-loyalty twin!
    activate(&mut s, jace, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 11);
    let tokens = s.battlefield_permanents_named(0, "Jace Token");
    assert_eq!(tokens.len(), 1);
    assert_eq!(
        counters_of(&s, tokens[0], CounterKind::Loyalty),
        2,
        "Doubling Season doubles empower counters on the chosen Jace token"
    );
}

#[test]
fn integrated_machinations_instant_speed_jace_token_on_opponents_turn() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{counters_of, has_action},
        play::{activate, cast_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::permanent::CounterKind,
    };

    let mut s = auto_setup(&["Jace's Machinations", "Plains"]);
    let mach = force_new_card_in_hand(&mut s, 0, "Jace's Machinations");

    // Advance to opponent's main phase; pass opponent priority so seat 0 casts the Instant!
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "2U");
    choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    cast_card(&mut s, mach);
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Jace Token")[0];
    assert_eq!(counters_of(&s, token, CounterKind::Loyalty), 8);

    // Opponent passes priority -> seat 0 activates the Jace token at instant speed on opponent's turn!
    choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    assert!(
        has_action(
            &s,
            |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == token)
        ),
        "Jace's Machinations grants instant-speed loyalty activation on opponent's turn"
    );
    activate(&mut s, token, 0); // -1: Surveil 1
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, token, CounterKind::Loyalty), 7);
    // Quota still enforced: cannot activate again this turn.
    choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == token)
    ));
}

#[test]
fn integrated_sanctum_lurker_zero_loyalty_and_way_growth() {
    use crate::support::{
        game::{force_new_card_in_hand, set_counters},
        inspect::counters_of,
        play::{activate, cast_card, settle},
    };
    use managym::state::{permanent::CounterKind, target::Target};

    let mut s = auto_setup(&[
        "Sanctum Lurker",
        "Way of the Mentor",
        "Way of the Necromancer",
        "Extended Absence",
        "Your Fate Ends Here",
        "Hill Giant",
    ]);
    let lurker_card = force_new_card_in_hand(&mut s, 0, "Sanctum Lurker");
    cast_card(&mut s, lurker_card);
    settle(&mut s);
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    set_counters(&mut s, jace, CounterKind::Loyalty, 3);
    // -3 to 0 loyalty -> survives under Sanctum Lurker!
    activate(&mut s, jace, 1);
    settle(&mut s);
    assert!(s.game().state.permanents[jace].is_some());
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 0);

    // Way of the Mentor + Way of the Necromancer grow it back via life gain and creature death.
    s.force_permanent_on_battlefield(0, "Way of the Mentor");
    s.force_permanent_on_battlefield(0, "Way of the Necromancer");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let abs = force_new_card_in_hand(&mut s, 0, "Extended Absence");
    cast_card(&mut s, abs);
    assert!(s.choose_target(Target::Permanent(opp_giant)));
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);

    let own_giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let kill = force_new_card_in_hand(&mut s, 0, "Your Fate Ends Here");
    cast_card(&mut s, kill);
    assert!(s.choose_target(Target::Permanent(own_giant)));
    settle(&mut s);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 2);
}

#[test]
fn integrated_ajani_unrelenting_paradox_and_ajani_resolute() {
    use crate::support::{
        game::move_from_library,
        inspect::counters_of,
        play::{activate, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, zone::ZoneType},
    };

    let mut s = auto_setup(&[
        "Ajani Unrelenting",
        "Way of the Paradox",
        "Ajani Resolute",
        "Plains",
    ]);
    let unrelenting = place_pw(&mut s, 0, "Ajani Unrelenting");
    let resolute = place_pw(&mut s, 0, "Ajani Resolute");
    s.force_permanent_on_battlefield(0, "Way of the Paradox");
    let life_before = s.game().state.players[0].life;
    let land1 = move_from_library(&mut s, 0, "Plains", ZoneType::Hand);
    let land2 = move_from_library(&mut s, 0, "Plains", ZoneType::Hand);

    // One +1 activation on Ajani Unrelenting triggers:
    // - Ajani Unrelenting: Cadet token
    // - Way of the Paradox: gain 1 life + extra land play
    // - Ajani Resolute (from that life gain): +1 loyalty counter on Ajani Resolute (2 -> 3)!
    activate(&mut s, unrelenting, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Cadet").len(), 1);
    assert_eq!(s.game().state.players[0].life, life_before + 1);
    assert_eq!(counters_of(&s, resolute, CounterKind::Loyalty), 3);
    for land in [land1, land2] {
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == land),
        );
    }
}

#[test]
fn integrated_vivien_emblem_survives_combat_death_and_opponent_sees_it() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::counters_of,
        play::{activate, choose, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        flow::{combat::AttackTarget, turn::StepKind},
        state::{card::Keyword, game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = auto_setup(&["Vivien Reid", "Hill Giant"]);
    let vivien = place_pw(&mut s, 0, "Vivien Reid");
    set_counters(&mut s, vivien, CounterKind::Loyalty, 10);
    let own_giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, opp_giant);

    // -8 creates Vivien's emblem; Vivien left at 2 loyalty.
    activate(&mut s, vivien, 2);
    settle(&mut s);
    assert_eq!(counters_of(&s, vivien, CounterKind::Loyalty), 2);

    // Opponent attacks Vivien with 3/3 Hill Giant -> Vivien dies!
    let vivien_obj = s.game().permanent_object(vivien).unwrap();
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(
            &mut s,
            |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == opp_giant && *obj == vivien_obj),
        );
    }
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().state.permanents[vivien].is_none());
    assert_eq!(s.game().characteristics(own_giant).pt(), (5, 5));
    assert!(s
        .game()
        .characteristics(own_giant)
        .keywords
        .has(Keyword::Indestructible));

    // Opponent viewer sees the emblem in command zone.
    let opp_obs = Observation::for_player(s.game(), PlayerId(1));
    let opp_emblems: Vec<_> = opp_obs
        .opponent_cards
        .iter()
        .filter(|row| row.zone == ZoneType::Command)
        .collect();
    assert_eq!(
        opp_emblems.len(),
        1,
        "opponent viewer sees Vivien's emblem after Vivien dies"
    );
}

#[test]
fn integrated_tomik_and_kaito_planeswalker_combat() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::has_action,
        play::{choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::{combat::AttackTarget, turn::StepKind},
        state::{game_object::PlayerId, zone::ZoneType},
    };

    // Part A: Tomik + two attackers at one planeswalker: second offer absent; both can still attack player.
    let mut s = auto_setup(&["Tomik, Orzhov Lawmage", "Ajani Resolute", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Tomik, Orzhov Lawmage");
    let opp_pw = place_pw(&mut s, 1, "Ajani Resolute");
    let opp_pw_obj = s.game().permanent_object(opp_pw).unwrap();
    let a1 = s.force_permanent_on_battlefield(0, "Hill Giant");
    let a2 = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, a1);
    clear_summoning_sickness(&mut s, a2);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    // First attacker attacks opp_pw.
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { attack: Some(AttackTarget::Permanent(obj)), .. } if *obj == opp_pw_obj),
    );
    // Second attacker cannot attack opp_pw, but CAN still attack Player 1!
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::DeclareAttacker { attack: Some(AttackTarget::Permanent(obj)), .. } if *obj == opp_pw_obj)
    ));
    assert!(has_action(
        &s,
        |a| matches!(a, Action::DeclareAttacker { attack: Some(AttackTarget::Player(p)), .. } if *p == PlayerId(1))
    ));

    // Part B: Kaito unblockable creature attacks opponent's planeswalker -> NO Kaito draw trigger.
    let mut s2 = auto_setup(&["Kaito, Cunning Infiltrator", "Ajani Resolute", "Hill Giant"]);
    place_pw(&mut s2, 0, "Kaito, Cunning Infiltrator");
    let opp_pw2 = place_pw(&mut s2, 1, "Ajani Resolute");
    let opp_pw2_obj = s2.game().permanent_object(opp_pw2).unwrap();
    let attacker = s2.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s2, attacker);
    let hand_before = s2.game().state.zones.size(ZoneType::Hand, PlayerId(0));

    s2.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s2,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == attacker && *obj == opp_pw2_obj),
    );
    settle(&mut s2);
    s2.advance_to_active_step(0, StepKind::End);
    assert_eq!(
        s2.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand_before,
        "damage to a planeswalker does not trigger Kaito's combat-damage-to-player trigger"
    );
}

#[test]
fn cruel_calculations_counts_the_target_librarys_committed_moves() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::zone_of,
        play::{cast_owned, settle, target_opponent},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Cruel Calculations", "Dryad Militant", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Dryad Militant");
    let exiled = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Graveyard);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    move_from_library(&mut s, 0, "Island", ZoneType::Graveyard);
    move_from_library(&mut s, 1, "Island", ZoneType::Graveyard);
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_owned(&mut s, "Cruel Calculations");
    target_opponent(&mut s);
    // The calculation happens as the spell resolves.
    move_from_library(&mut s, 1, "Swamp", ZoneType::Graveyard);
    assert_eq!(
        s.game().state.turn.history[1].cards_from_library_to_graveyard,
        2
    );
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
}

#[test]
fn surveillance_phantasm_can_attack_after_surveilling_without_moving_a_card() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{has_action, keywords, tapped},
        play::{activate, attack_with, choose, pass_until, pay_rest, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::card::Keyword,
    };

    let mut s = five_color_setup(&["Surveillance Phantasm", "Gray Ogre"]);
    let phantasm = s.force_permanent_on_battlefield(0, "Surveillance Phantasm");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, phantasm);
    clear_summoning_sickness(&mut s, ogre);

    let offers_phantasm = |s: &crate::support::game::Scenario| {
        has_action(s, |action| {
            matches!(action,
            Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == phantasm)
        })
    };
    let mut untouched = s.clone();
    untouched.advance_to_step(StepKind::DeclareAttackers);
    while untouched.action_space().kind == ActionSpaceKind::DeclareAttacker {
        assert!(!offers_phantasm(&untouched));
        untouched.decline_attack();
    }

    activate(&mut s, phantasm, 0);
    if s.game().state.stack_objects.is_empty() {
        pay_rest(&mut s);
    }
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(s.game().state.turn.history[0].surveilled);
    assert_eq!(
        s.game().state.turn.history[0].cards_from_library_to_graveyard,
        0
    );
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, phantasm);
    assert!(!tapped(&s, phantasm));
    assert!(keywords(&s, phantasm).has(Keyword::Defender));
}

#[test]
fn desperate_futurescribe_checks_scry_history_on_resolution() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, observed, offered_targets},
        play::{cast_owned, settle},
    };
    use managym::{flow::turn::StepKind, state::target::Target};

    let mut s = five_color_setup(&["Desperate Futurescribe", "Gray Ogre", "Opt"]);
    let scribe = s.force_permanent_on_battlefield(0, "Desperate Futurescribe");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_step(StepKind::BeginningOfCombat);
    let targets = offered_targets(&s);
    assert_eq!(targets, [Target::Permanent(ogre)]);
    assert!(!targets.contains(&Target::Permanent(scribe)));
    assert!(s.choose_target(Target::Permanent(ogre)));

    let mut untouched = s.clone();
    settle(&mut untouched);
    assert_eq!(counters(&untouched, ogre), 0);
    assert_eq!(observed(&untouched, ogre).power, 3);

    s.set_player_mana_pool(0, "U");
    cast_owned(&mut s, "Opt");
    settle(&mut s);
    assert!(s.game().state.turn.history[0].scried);
    assert_eq!(counters(&s, ogre), 1);
    s.advance_to_active_step(1, StepKind::Main);
    untouched.advance_to_active_step(1, StepKind::Main);
    assert_eq!(observed(&s, ogre).power, 3);
    assert_eq!(observed(&untouched, ogre).power, 2);
    assert!(!s.game().state.turn.history[0].scried);
}

#[test]
fn proctor_of_potential_records_each_own_creature_and_empty_library_surveils() {
    use crate::support::{
        game::{
            enter_battlefield, five_color_setup, move_card, move_to_hand, pin_top,
            plant_in_graveyard, put_onto_battlefield,
        },
        inspect::{can_activate_card, counters_of, library},
        play::{activate_card, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Proctor of Potential", "Gray Ogre"]);
    let proctor = plant_in_graveyard(&mut s, 0, "Proctor of Potential");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, proctor));

    pin_top(&mut s, &["Island"]);
    enter_battlefield(&mut s, "Proctor of Potential");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(
        s.game().state.turn.history[0].cards_from_library_to_graveyard,
        1
    );

    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "WU");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    for object in library(&s, 0) {
        move_card(&mut s, object, ZoneType::Exile);
    }
    put_onto_battlefield(&mut s, 1, "Gray Ogre");
    s.pass_priority();
    settle(&mut s);
    assert!(!s.game().state.turn.history[0].surveilled);
    assert!(!can_activate_card(&s, proctor));

    move_card(&mut s, ogre, ZoneType::Battlefield);
    s.pass_priority();
    settle(&mut s);
    assert!(s.game().state.turn.history[0].surveilled);
    assert_eq!(
        s.game().state.turn.history[0].cards_from_library_to_graveyard,
        0
    );
    activate_card(&mut s, proctor, 0);
    settle(&mut s);
    let permanents = s.battlefield_permanents_named(0, "Proctor of Potential");
    assert_eq!(permanents.len(), 2);
    assert_eq!(counters_of(&s, permanents[1], CounterKind::Finality), 1);
}

#[test]
fn darklight_phoenix_counts_deaths_across_seats_and_returns_only_its_own_incarnation() {
    use crate::support::{
        game::{five_color_setup, move_card, plant_in_graveyard},
        inspect::{card_of, zone_of},
        play::settle,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Darklight Phoenix", "Gray Ogre"]);
    let phoenix = plant_in_graveyard(&mut s, 0, "Darklight Phoenix");
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opposing = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let own = card_of(&s, own);
    let opposing = card_of(&s, opposing);
    move_card(&mut s, own, ZoneType::Graveyard);

    let mut one_death = s.clone();
    one_death.advance_to_step(StepKind::BeginningOfCombat);
    assert!(one_death.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&one_death, phoenix), Some(ZoneType::Graveyard));

    move_card(&mut s, opposing, ZoneType::Graveyard);
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let mut changed = s.clone();
    move_card(&mut changed, phoenix, ZoneType::Exile);
    move_card(&mut changed, phoenix, ZoneType::Graveyard);
    settle(&mut changed);
    assert_eq!(zone_of(&changed, phoenix), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, phoenix), Some(ZoneType::Battlefield));
}

#[test]
fn command_the_stage_leaves_the_new_cadet_unbuffed() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters,
        play::{cast_owned, settle},
    };
    use managym::state::game_object::PlayerId;

    let mut s = five_color_setup(&["Command the Stage"]);
    let existing = s
        .game_mut()
        .create_token("token.cadet", PlayerId(0))
        .unwrap();
    let opposing = s
        .game_mut()
        .create_token("token.cadet", PlayerId(1))
        .unwrap();
    cast_owned(&mut s, "Command the Stage");
    settle(&mut s);
    let cadets = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(cadets.len(), 2);
    assert_eq!(counters(&s, existing), 1);
    assert_eq!(counters(&s, cadets[1]), 0);
    assert_eq!(counters(&s, opposing), 0);
}

#[test]
fn grim_repriser_and_command_the_stage_read_the_correct_turns_noncombat_damage() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard, player_effect},
        inspect::{can_activate_card, counters_of, zone_of},
        play::{activate, activate_card, cast_owned, settle, target_opponent},
    };
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::turn_state, observation_rows::InputRows,
        },
        flow::turn::StepKind,
        state::{
            effect::{EffectDuration, Modification},
            game_object::PlayerId,
            permanent::CounterKind,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Grim Repriser",
        "Command the Stage",
        "Lightning Bolt",
        "Vindictive Warden",
    ]);
    let warden = s.force_permanent_on_battlefield(0, "Vindictive Warden");
    let grim = plant_in_graveyard(&mut s, 0, "Grim Repriser");
    let stage = plant_in_graveyard(&mut s, 0, "Command the Stage");
    assert_eq!(
        s.game()
            .state
            .turn
            .noncombat_damage_taken_last_turn(PlayerId(1)),
        0
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, stage), Some(ZoneType::Graveyard));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "3BRR");
    s.pass_priority();
    assert!(!can_activate_card(&s, grim));

    let mut prevented = s.clone();
    player_effect(
        &mut prevented,
        1,
        Modification::ProtectionFromEverything,
        EffectDuration::EndOfTurn,
    );
    activate(&mut prevented, warden, 0);
    settle(&mut prevented);
    prevented.pass_priority();
    assert!(!can_activate_card(&prevented, grim));
    prevented.advance_to_active_step(0, StepKind::Upkeep);
    assert!(prevented.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&prevented, stage), Some(ZoneType::Graveyard));
    assert_eq!(
        prevented
            .game()
            .state
            .turn
            .noncombat_damage_taken_last_turn(PlayerId(1)),
        0
    );

    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    s.pass_priority();
    assert!(can_activate_card(&s, grim));
    let mut activated = s.clone();
    activate_card(&mut activated, grim, 0);
    settle(&mut activated);
    let returned = activated.battlefield_permanents_named(0, "Grim Repriser")[0];
    assert_eq!(counters_of(&activated, returned, CounterKind::Finality), 1);

    let config = ObservationEncoderConfig::default();
    let observation = Observation::for_player(s.game(), PlayerId(1));
    let row = InputRows::read(&observation, &config).unwrap();
    assert_eq!(
        row.row("player_turn_state", 0)[turn_state::NONCOMBAT_DAMAGE_TAKEN],
        3.0
    );
    assert_eq!(
        row.row("player_turn_state", 0)[turn_state::NONCOMBAT_DAMAGE_TAKEN_LAST_TURN],
        0.0
    );

    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, stage), Some(ZoneType::Hand));
    s.set_player_mana_pool(0, "BR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, grim));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let json = observation.to_json();
    let decoded: Observation = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.to_json(), json);
    let row = InputRows::read(&decoded, &config).unwrap();
    assert_eq!(
        row.row("player_turn_state", 1)[turn_state::NONCOMBAT_DAMAGE_TAKEN],
        0.0
    );
    assert_eq!(
        row.row("player_turn_state", 1)[turn_state::NONCOMBAT_DAMAGE_TAKEN_LAST_TURN],
        3.0
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(
        s.game()
            .state
            .turn
            .noncombat_damage_taken_last_turn(PlayerId(1)),
        0
    );
}

#[test]
fn ruric_thar_magecrusher_loses_hexproof_only_after_committed_combat_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card, player_effect},
        inspect::{card_of, keywords, observed, permanent_of},
        play::{attack_with, cast_owned, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            card::Keyword,
            effect::{EffectDuration, Modification},
            target::Target,
            zone::ZoneType,
        },
    };

    let name = "Ruric Thar, Magecrusher";
    let mut s = five_color_setup(&[name, "Bite Down", "Gray Ogre"]);
    let ruric = s.force_permanent_on_battlefield(0, name);
    let object = card_of(&s, ruric);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ruric);
    assert!(keywords(&s, ruric).has(Keyword::Hexproof));

    cast_owned(&mut s, "Bite Down");
    assert!(s.choose_target(Target::Permanent(ruric)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ruric).has(Keyword::Hexproof));

    player_effect(
        &mut s,
        1,
        Modification::ProtectionFromEverything,
        EffectDuration::EndOfTurn,
    );
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ruric);
    s.advance_to_active_step(1, StepKind::Main);
    s.assert_life(1, 20);
    assert!(keywords(&s, ruric).has(Keyword::Hexproof));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ruric);
    s.advance_to_step(StepKind::End);
    s.assert_life(1, 13);
    assert!(observed(&s, ruric).dealt_combat_damage);
    assert!(!keywords(&s, ruric).has(Keyword::Hexproof));
    assert_eq!(s.game().state.turn.history[1].noncombat_damage_taken, 0);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, ruric).has(Keyword::Hexproof));
    move_card(&mut s, object, ZoneType::Exile);
    move_card(&mut s, object, ZoneType::Battlefield);
    let returned = permanent_of(&s, object).unwrap();
    assert!(!observed(&s, returned).dealt_combat_damage);
    assert!(keywords(&s, returned).has(Keyword::Hexproof));
}

#[test]
fn danitha_cast_triggers_read_all_targets_and_sword_uses_one_quota() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, keywords},
        play::{cast_owned, settle, target_opponent},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, target::Target},
    };

    let sword = "Danitha, Sword of Hope";
    let spear = "Danitha, Spear of Agony";
    let mut s = five_color_setup(&[
        sword,
        spear,
        "Bite Down",
        "Lightning Bolt",
        "Fireshrieker",
        "Gray Ogre",
    ]);
    let sword = s.force_permanent_on_battlefield(0, sword);
    let spear = s.force_permanent_on_battlefield(0, spear);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(keywords(&s, sword).has(Keyword::FirstStrike));
    assert!(keywords(&s, spear).has(Keyword::FirstStrike));

    let drawn = s.game().state.turn.history[0].cards_drawn;
    cast_owned(&mut s, "Bite Down");
    assert!(s.choose_target(Target::Permanent(sword)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, drawn + 1);
    assert_eq!(
        counters(&s, spear),
        1,
        "the second target clause is an opposing creature"
    );

    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(
        counters(&s, spear),
        2,
        "a player target qualifies independently"
    );

    cast_owned(&mut s, "Fireshrieker");
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, drawn + 1);
    assert_eq!(counters(&s, spear), 2);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "3");
    let drawn = s.game().state.turn.history[0].cards_drawn;
    cast_owned(&mut s, "Fireshrieker");
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, drawn + 1);
    assert_eq!(counters(&s, spear), 2);
}

#[test]
fn danitha_disjunction_counts_overlapping_alternatives_once() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::card_of,
        play::{cast_card, settle},
    };
    use managym::state::{
        ability::{Ability, TargetRequirement, TargetSpec, TriggerCondition},
        target::Target,
    };

    let name = "Danitha, Sword of Hope";
    let mut s = five_color_setup(&[name, "Fireshrieker"]);
    let sword = s.force_permanent_on_battlefield(0, name);
    let object = card_of(&s, sword);
    let Ability::Triggered { condition, .. } = &s.game().state[object].abilities[0];
    let TriggerCondition::OnceEachTurn { condition } = condition else {
        panic!("Sword of Hope has a turn limit");
    };
    let TriggerCondition::AnyOf(alternatives) = condition.as_ref() else {
        panic!("Sword of Hope has alternative cast conditions");
    };
    let conditions = [
        alternatives[0].clone(),
        alternatives[1].clone(),
        *condition.clone(),
    ];

    s.set_player_mana_pool(0, "3");
    let equipment = move_to_hand(&mut s, "Fireshrieker");
    s.game_mut().state[equipment].targeting =
        vec![TargetRequirement::one(TargetSpec::CreatureYouControl)];
    // Check each alternative separately, then their union without the turn limit.
    for condition in conditions {
        let mut branch = s.clone();
        let Ability::Triggered {
            condition: trigger, ..
        } = &mut branch.game_mut().state[object].abilities[0];
        *trigger = condition;
        cast_card(&mut branch, equipment);
        assert!(branch.choose_target(Target::Permanent(sword)));
        assert_eq!(
            branch.game().state.stack_objects.len(),
            2,
            "the spell and one trigger"
        );
        settle(&mut branch);
        assert_eq!(branch.game().state.turn.history[0].cards_drawn, 1);
    }
}

#[test]
fn tetsuko_umezawa_triggers_only_for_each_qualifying_committed_blocker() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, until_end_of_turn},
        inspect::{keywords, observed},
        play::{attack_with, cast_owned, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{
            card::Keyword, effect::Modification, game_object::PlayerId, stack_object::StackObject,
            target::Target,
        },
    };

    let name = "Tetsuko Umezawa, Pursuer";
    let mut s = five_color_setup(&[
        name,
        "Gray Ogre",
        "Glory Seeker",
        "Llanowar Elves",
        "Fireshrieker",
    ]);
    let tetsuko = s.force_permanent_on_battlefield(0, name);
    let low_power = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let low_toughness = s.force_permanent_on_battlefield(1, "Glory Seeker");
    let neither = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    until_end_of_turn(&mut s, low_power, Modification::pump(-1, 2));
    until_end_of_turn(&mut s, low_toughness, Modification::pump(2, -1));
    until_end_of_turn(&mut s, neither, Modification::pump(1, 1));
    clear_summoning_sickness(&mut s, tetsuko);

    cast_owned(&mut s, "Fireshrieker");
    settle(&mut s);
    assert!(keywords(&s, tetsuko).has(Keyword::DoubleStrike));
    let stats = observed(&s, tetsuko);
    assert_eq!((stats.power, stats.toughness), (3, 5));

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, tetsuko);
    s.advance_to_step(StepKind::DeclareBlockers);
    for _ in 0..3 {
        assert!(
            s.game().state.stack_objects.is_empty(),
            "the declaration is still in progress"
        );
        s.declare_block();
    }
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert_eq!(s.game().state.stack_objects.len(), 2);
    for blocker in [low_power, low_toughness] {
        assert!(s.game().state.stack_objects.iter().any(|object| matches!(
            object,
            StackObject::TriggeredAbility(trigger)
                if trigger.context == Some(Target::Permanent(blocker))
                    && trigger.player == Some(PlayerId(1))
        )));
    }
    settle(&mut s);
    s.assert_life(0, 20);
    s.assert_life(1, 18);
}

/// Forge, XMage and phase-rs bind "that creature's controller" when the
/// block trigger is put on the stack (XMage
/// `BlocksAllTriggeredAbilityTest::test_FilterAndTargetPlayer_TetsukoUmezawaPursuer`):
/// the blocker leaving first does not change who is dealt damage.
#[test]
fn tetsuko_umezawa_damages_the_blockers_controller_after_it_leaves() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card, until_end_of_turn},
        play::{attack_with, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{effect::Modification, zone::ZoneType},
    };

    let name = "Tetsuko Umezawa, Pursuer";
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let tetsuko = s.force_permanent_on_battlefield(0, name);
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(&mut s, blocker, Modification::pump(-1, 2));
    clear_summoning_sickness(&mut s, tetsuko);

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, tetsuko);
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let blocker = s.game().permanent_object(blocker).unwrap();
    move_card(&mut s, blocker, ZoneType::Graveyard);
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 20);
}

#[test]
fn roiling_canopy_counts_five_other_forests_at_trigger_and_resolution() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, force_lands},
        inspect::{offered_targets, pt_modifications, tapped},
        play::{activate, pay_rest, play_land, settle, tap_for_mana},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{mana::Mana, target::Target},
    };

    let name = "Roiling Canopy";
    let mut s = five_color_setup(&[name, "Gray Ogre", "Glory Seeker", "Goblin Firebomb"]);
    let canopy = enter_battlefield(&mut s, name);
    assert!(tapped(&s, canopy));
    let target = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let alternate = s.force_permanent_on_battlefield(0, "Glory Seeker");
    let firebomb = s.force_permanent_on_battlefield(1, "Goblin Firebomb");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    force_lands(&mut s, 0, "Forest", 3);
    s.game_mut().scenario_refresh_priority().unwrap();

    let mut four = s.clone();
    play_land(&mut four, "Forest");
    assert_eq!(four.action_space().kind, ActionSpaceKind::Priority);
    assert!(
        four.game().state.stack_objects.is_empty(),
        "the entrant is excluded"
    );

    force_lands(&mut s, 0, "Forest", 1);
    play_land(&mut s, "Forest");
    let mut offered = offered_targets(&s);
    offered.sort_unstable_by_key(|target| match target {
        Target::Permanent(id) => id.0,
        _ => usize::MAX,
    });
    assert_eq!(
        offered,
        [Target::Permanent(target), Target::Permanent(alternate)]
    );
    assert!(s.choose_target(Target::Permanent(target)));

    let mut after_removal = s.clone();
    after_removal.pass_priority();
    activate(&mut after_removal, firebomb, 0);
    assert!(after_removal.choose_target(Target::Permanent(forest)));
    if after_removal.action_space().kind != ActionSpaceKind::Priority {
        pay_rest(&mut after_removal);
    }
    settle(&mut after_removal);
    assert_eq!(pt_modifications(&after_removal, target), (0, 0));

    settle(&mut s);
    assert_eq!(pt_modifications(&s, target), (3, 3));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(pt_modifications(&s, target), (0, 0));
    assert!(!tapped(&s, canopy));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    s.allow_priority_floats();
    tap_for_mana(&mut s, canopy);
    assert_eq!(
        *s.game().state.players[0].mana_pool.mana(),
        Mana::parse("G")
    );
}

#[test]
fn ingris_stingerquill_uses_each_attackers_lifelink_and_gives_the_new_cadet_haste() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, until_end_of_turn},
        inspect::{card_of, keywords},
        play::{activate, attack_with_group, pay_rest, settle},
    };
    use managym::{
        flow::{event::GameEvent, turn::StepKind},
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            zone::ZoneType,
        },
    };

    let name = "Ingris Stingerquill";
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let ingris = s.force_permanent_on_battlefield(0, name);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    for id in [ingris, ogre] {
        until_end_of_turn(
            &mut s,
            id,
            Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
        );
    }
    assert!(keywords(&s, ingris).has(Keyword::Flying));

    activate(&mut s, ingris, 0);
    if s.game().state.stack_objects.is_empty() {
        pay_rest(&mut s);
    }
    settle(&mut s);
    let [cadet] = s.battlefield_permanents_named(0, "Cadet")[..] else {
        panic!("one Cadet");
    };
    assert!(keywords(&s, cadet).has(Keyword::Haste));
    assert!(keywords(&s, ingris).has(Keyword::Haste));
    let ogre_object = card_of(&s, ogre);
    let cadet_object = card_of(&s, cadet);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[ogre, cadet]);

    let mut departed = s.clone();
    departed
        .game_mut()
        .move_object(ogre_object, ZoneType::Graveyard);
    for mut branch in [s, departed] {
        settle(&mut branch);
        assert_eq!(branch.current_step(), StepKind::DeclareAttackers);
        branch.assert_life(0, 21);
        branch.assert_life(1, 18);
        let mut sources = branch
            .drain_events()
            .into_iter()
            .filter_map(|event| match event {
                GameEvent::DamageDealt {
                    source,
                    amount: 1,
                    combat: false,
                    ..
                } => source,
                _ => None,
            })
            .collect::<Vec<_>>();
        sources.sort_unstable();
        assert_eq!(sources.len(), 2);
        assert!(sources.contains(&ogre_object) && sources.contains(&cadet_object));
    }
}

#[test]
fn gallia_the_merrymaker_and_mabel_valley_hero_use_current_entrants() {
    use crate::support::{
        game::{enters_battlefield_with_triggers, five_color_unfunded_setup, set_counters},
        inspect::{card_of, counters_of, offered_targets, permanent_of},
        play::{activate, enter_until_target, offers_ability, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind, target::Target, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Gallia, the Merrymaker",
        "Mabel, Valley Hero",
        "Gray Ogre",
        "Llanowar Elves",
        "Hill Giant",
    ]);
    let older = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let gallia = enters_battlefield_with_triggers(&mut s, 0, "Gallia, the Merrymaker");
    let elves = enters_battlefield_with_triggers(&mut s, 1, "Llanowar Elves");
    let mabel = enter_until_target(&mut s, "Mabel, Valley Hero");
    let mabel = permanent_of(&s, mabel).unwrap();
    let targets = offered_targets(&s);
    for eligible in [mabel, gallia, elves] {
        assert!(targets.contains(&Target::Permanent(eligible)));
    }
    assert!(!targets.contains(&Target::Permanent(older)));
    assert!(!s.game().characteristics(mabel).keywords.has(Keyword::Haste));
    assert!(s.choose_target(Target::Permanent(mabel)));
    settle(&mut s);
    assert_eq!(counters_of(&s, mabel, CounterKind::PlusOnePlusOne), 1);
    assert!(s.game().characteristics(mabel).keywords.has(Keyword::Haste));

    let mut same_turn = s.clone();
    same_turn.set_player_mana_pool(0, "CR");
    activate(&mut same_turn, gallia, 0);
    assert!(same_turn.choose_target(Target::Permanent(elves)));
    settle(&mut same_turn);
    assert_eq!(
        counters_of(&same_turn, elves, CounterKind::PlusOnePlusOne),
        1
    );
    assert!(!same_turn
        .game()
        .characteristics(elves)
        .keywords
        .has(Keyword::Haste));
    assert_eq!(counters_of(&s, elves, CounterKind::PlusOnePlusOne), 0);

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "CR");
    assert!(
        !offers_ability(&mut s, gallia, 0),
        "all the creatures are older"
    );
    let original = card_of(&s, elves);
    let exiled = s.game_mut().move_object(original, ZoneType::Exile);
    let returned = s.game_mut().move_object(exiled, ZoneType::Battlefield);
    assert_ne!(returned, original);
    let returned = s.game().state.permanent_of(returned).unwrap();
    assert!(offers_ability(&mut s, gallia, 0));

    let giant = enters_battlefield_with_triggers(&mut s, 0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::Stun, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&Target::Permanent(returned)));
    assert!(targets.contains(&Target::Permanent(giant)));
    assert!(s.choose_target(Target::Permanent(returned)));
    settle(&mut s);
    assert_eq!(counters_of(&s, returned, CounterKind::PlusOnePlusOne), 1);
    assert!(!s.game().characteristics(giant).keywords.has(Keyword::Haste));

    s.pass_priority();
    activate(&mut s, gallia, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    assert!(s.game().characteristics(giant).keywords.has(Keyword::Haste));
}

#[test]
fn solitary_cell_exiles_eligible_permanents_only_while_its_source_survives() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{now, offered_targets, zone_of},
        play::{enter_until_target, settle},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Solitary Cell", "Gray Ogre", "Hill Giant"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Plains");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let target_card = s.game().permanent_object(target).unwrap();
    let cell = enter_until_target(&mut s, "Solitary Cell");
    let cell = now(&s, cell);
    assert_eq!(offered_targets(&s), [Target::Permanent(target)]);
    assert!(s.choose_target(Target::Permanent(target)));

    let mut removed_in_response = s.clone();
    removed_in_response
        .game_mut()
        .move_object(cell, ZoneType::Graveyard);
    removed_in_response
        .game_mut()
        .scenario_refresh_priority()
        .unwrap();
    settle(&mut removed_in_response);
    assert_eq!(
        zone_of(&removed_in_response, target_card),
        Some(ZoneType::Battlefield)
    );

    settle(&mut s);
    assert_eq!(zone_of(&s, target_card), Some(ZoneType::Exile));
    s.game_mut().move_object(cell, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, target_card), Some(ZoneType::Battlefield));
}

#[test]
fn solitary_cell_pays_only_with_legends_and_fires_committed_discard_triggers() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::{activate, offers_ability, select_card, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
            observation_encoder::ObservationEncoderConfig,
            observation_rows::InputRows,
        },
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Solitary Cell",
        "Tinybones, Pocket Nuisance",
        "Titanbones, Towering Heart",
        "Mabel, Valley Hero",
    ]);
    let cell = s.force_permanent_on_battlefield(0, "Solitary Cell");
    s.force_permanent_on_battlefield(0, "Tinybones, Pocket Nuisance");
    s.set_player_mana_pool(0, "C");
    let plains = force_new_card_in_hand(&mut s, 0, "Plains");
    assert!(!offers_ability(&mut s, cell, 0));

    let titanbones = force_new_card_in_hand(&mut s, 0, "Titanbones, Towering Heart");
    let mut forced = s.clone();
    forced.game_mut().skip_trivial = true;
    activate(&mut forced, cell, 0);
    assert_eq!(zone_of(&forced, titanbones), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&forced, plains), Some(ZoneType::Hand));

    let mabel = force_new_card_in_hand(&mut s, 0, "Mabel, Valley Hero");
    assert!(offers_ability(&mut s, cell, 0));
    activate(&mut s, cell, 0);
    let discard = s.action_space();
    assert_eq!(discard.kind, ActionSpaceKind::Discard);
    assert_eq!(
        discard.actions,
        [titanbones, mabel].map(|object| Action::SelectCard {
            player: PlayerId(0),
            object
        })
    );
    let owner = s.game().decision_context(PlayerId(0)).unwrap();
    assert!(owner.instruction.contains("legendary card"));
    for (viewer, count) in [(PlayerId(0), 2), (PlayerId(1), 0)] {
        let obs = Observation::for_player(s.game(), viewer);
        assert_eq!(obs.action_space.actions.len(), count);
        InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
    }

    let mut alternate = s.clone();
    select_card(&mut alternate, mabel);
    settle(&mut alternate);
    assert_eq!(alternate.game().state.players[0].life, 20);
    assert_eq!(alternate.game().state.players[1].life, 19);
    assert_eq!(zone_of(&s, mabel), Some(ZoneType::Hand));

    select_card(&mut s, titanbones);
    settle(&mut s);
    assert!(s.game().state.permanents[cell].as_ref().unwrap().tapped);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(s.game().state.players[0].life, 23);
    assert_eq!(s.game().state.players[1].life, 19);
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
    assert_eq!(zone_of(&s, titanbones), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, plains), Some(ZoneType::Hand));
}

#[test]
fn germinate_recruits_uses_gross_life_gain_after_homestead_and_propagator() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup, move_from_library},
        inspect::{counters, has_action, keywords},
        play::{
            activate, cast_card, cast_owned, choose, play_land, resolve_until_priority, settle,
            tap_for_mana,
        },
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{card::Keyword, game_object::PlayerId, mana::Mana, target::Target, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Germinate Recruits",
        "Unflinching Hortimancer",
        "Greenhouse Propagator",
        "Bloombrute",
        "Kwia Vigorbloom",
        "Koth of the Homestead",
        "Lyra, Archangel of Dawn",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let hortimancer = s.force_permanent_on_battlefield(0, "Unflinching Hortimancer");
    let bloombrute = s.force_permanent_on_battlefield(0, "Bloombrute");
    let kwia = s.force_permanent_on_battlefield(0, "Kwia Vigorbloom");
    s.force_permanent_on_battlefield(0, "Koth of the Homestead");
    let lyra = s.force_permanent_on_battlefield(0, "Lyra, Archangel of Dawn");
    let enemy_angel = s.force_permanent_on_battlefield(1, "Lyra, Archangel of Dawn");
    let propagator = enter_battlefield(&mut s, "Greenhouse Propagator");
    resolve_until_priority(&mut s);
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");

    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |action| {
        matches!(action, Action::TapForMana { permanent, .. } if *permanent == propagator)
    }));
    s.assert_life(0, 20);

    play_land(&mut s, "Plains");
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    s.step_action(0);
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    assert_eq!(counters(&s, enemy), 1);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
    let [lotus] = s.battlefield_permanents_named(0, "Lotus")[..] else {
        panic!("one Lotus after the first gain");
    };

    enter_battlefield(&mut s, "Gray Ogre");
    resolve_until_priority(&mut s);
    s.assert_life(0, 22);
    assert_eq!(counters(&s, hortimancer), 2);
    assert_eq!(counters(&s, lyra), 2);
    assert_eq!(counters(&s, kwia), 0);
    assert_eq!(counters(&s, enemy_angel), 0);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
    assert_eq!(s.battlefield_permanents_named(0, "Lotus"), [lotus]);

    activate(&mut s, lotus, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 5);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(s.battlefield_permanents_named(0, "Lotus").is_empty());
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(
        *s.game().state.players[0].mana_pool.mana(),
        Mana::parse("WWW")
    );

    s.pass_priority();
    s.set_player_mana_pool(1, "R");
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.assert_life(0, 19);

    cast_owned(&mut s, "Germinate Recruits");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Cadet").len(), 2);
    s.assert_life(0, 21);
    assert_eq!(counters(&s, hortimancer), 4);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);

    s.set_player_mana_pool(0, "4GW");
    activate(&mut s, bloombrute, 0);
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    assert!(keywords(&s, enemy).has(Keyword::Trample));
    assert!(keywords(&s, enemy).has(Keyword::Lifelink));

    // A later turn resets both quotas and lets Propagator tap.
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    assert!(!keywords(&s, enemy).has(Keyword::Lifelink));
    tap_for_mana(&mut s, propagator);
    assert_eq!(
        *s.game().state.players[0].mana_pool.mana(),
        Mana::parse("G")
    );
    let drawn = s.game().state.turn.history[0].cards_drawn;
    enter_battlefield(&mut s, "Gray Ogre");
    resolve_until_priority(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, drawn + 1);
    assert_eq!(s.battlefield_permanents_named(0, "Lotus").len(), 1);
}

#[test]
fn unflinching_hortimancer_wards_against_an_unpaid_opposing_spell() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::zone_of,
        play::{cast_card, settle},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Unflinching Hortimancer", "Lightning Bolt"]);
    let cleric = s.force_permanent_on_battlefield(0, "Unflinching Hortimancer");
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    s.pass_priority();
    s.set_player_mana_pool(1, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(cleric)));
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert!(s.game().state.permanents[cleric].is_some());
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
}

#[test]
fn apex_witchstalker_gains_on_entry_and_death_and_cycles_from_hand() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup, move_card, move_to_hand},
        inspect::{card_of, keywords, library_card, zone_of},
        play::{activate_card, pass_until, resolve_until_priority, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::event::GameEvent,
        state::{card::Keyword, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Apex Witchstalker", "Gray Ogre"]);
    let mut cycling = s.clone();
    let wolf = enter_battlefield(&mut s, "Apex Witchstalker");
    assert!(keywords(&s, wolf).has(Keyword::Menace));
    resolve_until_priority(&mut s);
    s.assert_life(0, 22);
    let object = card_of(&s, wolf);
    move_card(&mut s, object, ZoneType::Graveyard);
    resolve_until_priority(&mut s);
    s.assert_life(0, 24);

    cycling.set_player_mana_pool(0, "2");
    let hand = move_to_hand(&mut cycling, "Apex Witchstalker");
    let basic = library_card(&cycling, 0, "Swamp");
    let ineligible = library_card(&cycling, 0, "Gray Ogre");
    activate_card(&mut cycling, hand, 0);
    assert_eq!(zone_of(&cycling, hand), Some(ZoneType::Graveyard));
    pass_until(&mut cycling, ActionSpaceKind::LookAndSelect);
    assert!(!cycling
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == ineligible)));
    let definition = cycling.game().state[basic].definition_id;
    select_card(&mut cycling, basic);
    settle(&mut cycling);
    assert_eq!(zone_of(&cycling, basic), Some(ZoneType::Hand));
    assert!(cycling.drain_events().iter().any(
        |event| matches!(event, GameEvent::CardRevealed { definition: found, .. } if *found == definition)
    ));
    cycling.assert_life(0, 20);
}

#[test]
fn gardenize_banks_own_deaths_for_its_controllers_first_main() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        inspect::{card_of, counters_of},
        play::{resolve_top, resolve_until_priority},
    };
    use managym::{
        flow::turn::StepKind,
        state::{mana::Mana, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Gardenize", "Gray Ogre"]);
    let gardenize = s.force_permanent_on_battlefield(0, "Gardenize");
    for seat in [0, 1, 0] {
        let creature = s.force_permanent_on_battlefield(seat, "Gray Ogre");
        let object = card_of(&s, creature);
        move_card(&mut s, object, ZoneType::Graveyard);
        resolve_until_priority(&mut s);
    }
    assert_eq!(counters_of(&s, gardenize, CounterKind::Charge), 2);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().state.stack_objects.is_empty());
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);

    let mut departed = s.clone();
    let object = card_of(&s, gardenize);
    move_card(&mut departed, object, ZoneType::Graveyard);
    for branch in [&mut s, &mut departed] {
        resolve_top(branch);
        assert_eq!(
            *branch.game().state.players[0].mana_pool.mana(),
            Mana::parse("GG")
        );
    }
}

#[test]
fn denzilore_saheeli_consul_and_proft_share_completed_keyword_actions() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{counters, keywords},
        play::{activate, cast_owned, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::card::Keyword,
    };

    let mut s = five_color_unfunded_setup(&[
        "Denzilore Fatehold",
        "Saheeli, Consul of Oversight",
        "Proft, Consulting Detective",
        "Surveillance Phantasm",
        "Opt",
    ]);
    let denzilore = s.force_permanent_on_battlefield(0, "Denzilore Fatehold");
    let saheeli = s.force_permanent_on_battlefield(0, "Saheeli, Consul of Oversight");
    let proft = s.force_permanent_on_battlefield(0, "Proft, Consulting Detective");
    let phantasm = s.force_permanent_on_battlefield(0, "Surveillance Phantasm");
    let enemy = s.force_permanent_on_battlefield(1, "Surveillance Phantasm");

    s.set_player_mana_pool(0, "5U");
    activate(&mut s, phantasm, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(counters(&s, denzilore), 0);
    assert!(s
        .battlefield_permanents_named(0, "Thopter Token")
        .is_empty());
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let mut declined = s.clone();
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    for branch in [&mut s, &mut declined] {
        settle(branch);
        for creature in [denzilore, saheeli, phantasm] {
            assert_eq!(counters(branch, creature), 1);
        }
        assert_eq!(counters(branch, enemy), 0);
        let [thopter] = branch.battlefield_permanents_named(0, "Thopter Token")[..] else {
            panic!("the first surveil triggers Saheeli");
        };
        assert!(keywords(branch, thopter).has(Keyword::Flying));
        assert!(branch.game().characteristics(thopter).types.is_artifact());
    }
    assert_eq!(counters(&s, proft), 2);
    assert_eq!(counters(&declined, proft), 1);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
    assert_eq!(declined.game().state.turn.history[0].cards_drawn, 0);

    s.set_player_mana_pool(0, "5U");
    activate(&mut s, phantasm, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(counters(&s, denzilore), 2);
    assert_eq!(counters(&s, proft), 4);
    assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 1);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 2);

    s.set_player_mana_pool(0, "U");
    cast_owned(&mut s, "Opt");
    settle(&mut s);
    assert_eq!(counters(&s, denzilore), 3);
    assert_eq!(counters(&s, proft), 5);
    assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 1);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 3);
}

#[test]
fn solarium_sentry_checks_opposing_casts_and_mana_value() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        play::{cast_card, cast_owned, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s =
        five_color_unfunded_setup(&["Solarium Sentry", "Opt", "Teach by Example", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Solarium Sentry");
    s.set_player_mana_pool(0, "U");
    cast_owned(&mut s, "Opt");
    settle(&mut s);
    s.assert_life(0, 20);

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2R");
    let ogre = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    cast_card(&mut s, ogre);
    settle(&mut s);
    s.assert_life(0, 20);

    s.set_player_mana_pool(1, "UU");
    let teach = move_from_library(&mut s, 1, "Teach by Example", ZoneType::Hand);
    cast_card(&mut s, teach);
    settle(&mut s);
    s.assert_life(0, 22);
    s.set_player_mana_pool(1, "U");
    let opt = move_from_library(&mut s, 1, "Opt", ZoneType::Hand);
    cast_card(&mut s, opt);
    let drawn = s.game().state.turn.history[1].cards_drawn;
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[1].cards_drawn, drawn + 2);
    s.assert_life(0, 24);
}

#[test]
fn koth_the_geomancer_and_master_of_barbs_read_land_and_damage_events() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, move_card},
        inspect::{card_of, pt_modifications},
        play::{attack_with, play_land, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{mana::Mana, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Koth, the Geomancer", "Master of Barbs", "Gray Ogre"]);
    let koth = s.force_permanent_on_battlefield(0, "Koth, the Geomancer");
    let bard = s.force_permanent_on_battlefield(0, "Master of Barbs");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut plain = s.clone();
    let mountain = play_land(&mut s, "Mountain");
    let object = card_of(&s, mountain);
    move_card(&mut s, object, ZoneType::Graveyard);
    play_land(&mut plain, "Plains");

    for branch in [&mut s, &mut plain] {
        settle(branch);
        branch.assert_life(1, 19);
        assert_eq!(pt_modifications(branch, koth), (1, 0));
        assert_eq!(pt_modifications(branch, bard), (1, 0));
        assert_eq!(pt_modifications(branch, enemy), (0, 0));
    }
    assert_eq!(
        *s.game().state.players[0].mana_pool.mana(),
        Mana::parse("R")
    );
    assert_eq!(plain.game().state.players[0].mana_pool.total(), 0);

    clear_summoning_sickness(&mut s, koth);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, koth);
    s.advance_to_step(StepKind::End);
    s.assert_life(1, 15);
    assert_eq!(pt_modifications(&s, bard), (1, 0));
}

#[test]
fn lyra_tolarian_archangel_stacks_delayed_triggers_and_checks_both_end_steps() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{keywords, observed},
        play::{activate, attack_with, cast_owned, settle},
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};

    let mut s = five_color_unfunded_setup(&["Lyra, Tolarian Archangel", "Quick Study", "Opt"]);
    let lyra = s.force_permanent_on_battlefield(0, "Lyra, Tolarian Archangel");
    clear_summoning_sickness(&mut s, lyra);
    let mut opponent_turn = s.clone();

    for _ in 0..2 {
        s.set_player_mana_pool(0, "3UU");
        activate(&mut s, lyra, 0);
        settle(&mut s);
    }
    assert_eq!(s.game().state.delayed_triggers.len(), 2);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, lyra);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 4);
    s.assert_life(1, 17);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Angel Token").len(), 1);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().state.delayed_triggers.is_empty());

    opponent_turn.advance_to_active_step(1, StepKind::Main);
    opponent_turn.pass_priority();
    opponent_turn.set_player_mana_pool(0, "2U");
    cast_owned(&mut opponent_turn, "Quick Study");
    settle(&mut opponent_turn);
    let mut two_draws = opponent_turn.clone();
    two_draws.advance_to_step(StepKind::End);
    settle(&mut two_draws);
    assert!(two_draws
        .battlefield_permanents_named(0, "Angel Token")
        .is_empty());

    if opponent_turn
        .action_space()
        .player
        .is_some_and(|player| player.0 == 1)
    {
        opponent_turn.pass_priority();
    }
    opponent_turn.set_player_mana_pool(0, "U");
    cast_owned(&mut opponent_turn, "Opt");
    settle(&mut opponent_turn);
    opponent_turn.advance_to_step(StepKind::End);
    settle(&mut opponent_turn);
    let [angel] = opponent_turn.battlefield_permanents_named(0, "Angel Token")[..] else {
        panic!("three draws on either player's turn create the Angel");
    };
    let stats = observed(&opponent_turn, angel);
    assert_eq!((stats.power, stats.toughness), (3, 3));
    assert!(keywords(&opponent_turn, angel).has(Keyword::Flying));
}

#[test]
fn edgar_moonlit_sovereign_checks_cast_history_and_the_counter_kind() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        inspect::counters,
        play::{activate, cast_owned, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};

    let mut s = five_color_unfunded_setup(&["Edgar, Moonlit Sovereign", "Gray Ogre", "Opt"]);
    let edgar = s.force_permanent_on_battlefield(0, "Edgar, Moonlit Sovereign");
    let plus = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let charge = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opposing = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, plus, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, charge, CounterKind::Charge, 1);
    set_counters(&mut s, opposing, CounterKind::PlusOnePlusOne, 1);

    let mut cast = s.clone();
    cast.set_player_mana_pool(0, "U");
    cast_owned(&mut cast, "Opt");
    settle(&mut cast);
    cast.advance_to_step(StepKind::End);
    settle(&mut cast);
    assert_eq!(counters(&cast, edgar), 0);

    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(counters(&s, edgar), 2);
    s.set_player_mana_pool(0, "4G");
    activate(&mut s, edgar, 0);
    settle(&mut s);
    assert_eq!(counters(&s, edgar), 3);
    assert_eq!(counters(&s, plus), 2);
    assert_eq!(counters(&s, charge), 0);
    assert_eq!(counters(&s, opposing), 1);
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    assert_eq!(counters(&s, edgar), 3);
}

#[test]
fn sculpture_treasure_needs_to_be_ready_and_mowu_is_legendary() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::observed,
        play::{activate, choose, offers_ability, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, mana::Mana},
    };

    let mut s = five_color_unfunded_setup(&[]);
    s.allow_priority_floats();
    let sculpture = s
        .game_mut()
        .create_token("token.sculpture_treasure", PlayerId(0))
        .unwrap();
    assert!(!offers_ability(&mut s, sculpture, 0));
    clear_summoning_sickness(&mut s, sculpture);
    assert!(offers_ability(&mut s, sculpture, 0));
    activate(&mut s, sculpture, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().actions.len(), 5);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert!(s
        .battlefield_permanents_named(0, "Sculpture Treasure Token")
        .is_empty());
    assert_eq!(
        *s.game().state.players[0].mana_pool.mana(),
        Mana::parse("G")
    );

    for _ in 0..2 {
        s.game_mut()
            .create_token("token.mowu", PlayerId(0))
            .unwrap();
    }
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    settle(&mut s);
    let [mowu] = s.battlefield_permanents_named(0, "Mowu")[..] else {
        panic!("the legend rule keeps one Mowu");
    };
    let stats = observed(&s, mowu);
    assert_eq!((stats.power, stats.toughness), (3, 3));
}

#[test]
fn fateshaper_aspirant_selects_its_mode_before_the_target() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{counters, keywords, offered_targets, zone_of},
        play::{cast, choose_mode, resolve_top, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Fateshaper Aspirant", "Tomik, Orzhov Lawmage", "Gray Ogre"]);
    let tomik = plant_in_graveyard(&mut s, 0, "Tomik, Orzhov Lawmage");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "4W");
    cast(&mut s, "Fateshaper Aspirant");
    resolve_top(&mut s);

    let mut recover = s.clone();
    choose_mode(&mut recover, 0);
    assert_eq!(offered_targets(&recover), [Target::GraveyardCard(tomik)]);
    assert!(recover.choose_target(Target::GraveyardCard(tomik)));
    settle(&mut recover);
    assert_eq!(zone_of(&recover, tomik), Some(ZoneType::Hand));

    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    assert_eq!(zone_of(&s, tomik), Some(ZoneType::Graveyard));
}

#[test]
fn flickering_hound_resets_memory_traps_link_before_the_original_trigger_resolves() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{card_of, now, offered_targets, permanent_of, zone_of},
        play::{cast, choose_mode, resolve_top, settle},
    };
    use managym::state::{effect::Modification, game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Flickering Hound",
        "Memory Trap",
        "Divining Duelist",
        "Gray Ogre",
        "Undulating Witness",
    ]);
    let hound = s.force_permanent_on_battlefield(0, "Flickering Hound");
    let original_victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let new_victim = s.force_permanent_on_battlefield(1, "Undulating Witness");
    let original_card = card_of(&s, original_victim);
    let new_card = card_of(&s, new_victim);

    s.set_player_mana_pool(0, "2W");
    let trap = cast(&mut s, "Memory Trap");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(original_victim)));
    let old_trap = now(&s, trap);
    let permanent = permanent_of(&s, old_trap).unwrap();
    until_end_of_turn(&mut s, permanent, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        permanent,
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(2),
        },
    );

    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Divining Duelist");
    assert!(!offered_targets(&s).contains(&Target::Permanent(hound)));
    assert!(s.choose_target(Target::Permanent(permanent)));
    resolve_top(&mut s);
    assert_ne!(now(&s, trap), old_trap);
    assert!(s.choose_target(Target::Permanent(new_victim)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, new_card), Some(ZoneType::Exile));

    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    s.choose_target_named("Divining Duelist");
    settle(&mut s);
    assert_eq!(zone_of(&s, original_card), Some(ZoneType::Battlefield));

    let new_trap = now(&s, trap);
    crate::support::game::move_card(&mut s, new_trap, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, new_card), Some(ZoneType::Battlefield));
}

#[test]
fn flickering_hound_returns_a_stolen_creature_to_its_owner_and_offers_zero_targets() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, now, offered_targets, permanent, permanent_of},
        play::{cast, choose, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        state::game_object::{PlayerId, Target},
    };

    let mut s = five_color_setup(&["Flickering Hound", "Agent of Treachery", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "5UU");
    cast(&mut s, "Agent of Treachery");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(0));

    let hound = s.force_permanent_on_battlefield(0, "Flickering Hound");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Gray Ogre");
    assert!(offered_targets(&s).contains(&Target::Permanent(ogre)));
    assert!(!offered_targets(&s).contains(&Target::Permanent(hound)));
    let mut decline = s.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(permanent(&decline, ogre).controller, PlayerId(0));
    assert_eq!(now(&decline, card), card);

    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_ne!(now(&s, card), card);
    assert_eq!(
        permanent(&s, permanent_of(&s, card).unwrap()).controller,
        PlayerId(1)
    );
}

#[test]
fn generous_revival_targets_small_own_creatures_and_flashback_exiles_it() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{counters, now, offered_targets, permanent_of, zone_of},
        play::{cast, cast_card, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Generous Revival", "Flickering Hound", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Flickering Hound");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let revival = cast(&mut s, "Generous Revival");
    assert_eq!(offered_targets(&s), [Target::GraveyardCard(ogre)]);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, permanent_of(&s, ogre).unwrap()), 1);
    assert_eq!(zone_of(&s, revival), Some(ZoneType::Graveyard));

    let second = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let flashback = now(&s, revival);
    s.set_player_mana_pool(0, "4W");
    cast_card(&mut s, flashback);
    assert!(s.choose_target(Target::GraveyardCard(second)));
    settle(&mut s);
    assert_eq!(counters(&s, permanent_of(&s, second).unwrap()), 1);
    assert_eq!(zone_of(&s, revival), Some(ZoneType::Exile));
}

#[test]
fn graft_surgeon_keeps_counters_through_base_changes_and_passes_all_of_them_on_death() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, offered_targets},
        play::{bolt, cast, choose, choose_mode, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, permanent::CounterKind},
    };

    let mut s = five_color_setup(&[
        "Graft Surgeon",
        "Multiply by Zero",
        "Perfected Theory",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    cast(&mut s, "Graft Surgeon");
    settle(&mut s);
    let surgeon = s.battlefield_permanents_named(0, "Graft Surgeon")[0];
    let heir = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(counters_of(&s, surgeon, CounterKind::PlusOnePlusOne), 1);
    set_counters(&mut s, surgeon, CounterKind::Stun, 2);
    cast(&mut s, "Multiply by Zero");
    assert!(s.choose_target(Target::Permanent(surgeon)));
    settle(&mut s);
    let stats = s.game().characteristics(surgeon);
    assert_eq!((stats.power, stats.toughness), (1, 1));

    for (mode, expected) in [(0, (2, 2)), (1, (5, 6))] {
        let mut branch = s.clone();
        cast(&mut branch, "Perfected Theory");
        choose_mode(&mut branch, mode);
        assert!(branch.choose_target(Target::Permanent(surgeon)));
        settle(&mut branch);
        let stats = branch.game().characteristics(surgeon);
        assert_eq!((stats.power, stats.toughness), expected);
    }

    bolt(&mut s, surgeon);
    assert_eq!(offered_targets(&s), [Target::Permanent(heir)]);
    assert!(!offered_targets(&s).contains(&Target::Permanent(enemy)));
    let mut decline = s.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(counters_of(&decline, heir, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&decline, heir, CounterKind::Stun), 0);

    assert!(s.choose_target(Target::Permanent(heir)));
    settle(&mut s);
    assert_eq!(counters_of(&s, heir, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, heir, CounterKind::Stun), 2);
}

#[test]
fn predictive_preparations_counts_each_of_two_distinct_targets_then_flashbacks_for_one() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, now, offered_targets, zone_of},
        play::{cast, cast_card, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Predictive Preparations", "Gray Ogre", "Undulating Witness"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Undulating Witness");
    let spell = cast(&mut s, "Predictive Preparations");
    assert!(s.choose_target(Target::Permanent(first)));
    assert_eq!(offered_targets(&s), [Target::Permanent(second)]);
    assert!(s.choose_target(Target::Permanent(second)));
    settle(&mut s);
    assert_eq!((counters(&s, first), counters(&s, second)), (1, 1));

    let flashback = now(&s, spell);
    cast_card(&mut s, flashback);
    assert!(s.choose_target(Target::Permanent(first)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!((counters(&s, first), counters(&s, second)), (2, 1));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn shatterwing_pegasus_buffs_current_creatures_on_each_activation() {
    use crate::support::{
        game::five_color_setup,
        inspect::pt_modifications,
        play::{activate, settle},
    };

    let mut s = five_color_setup(&["Shatterwing Pegasus", "Gray Ogre"]);
    let pegasus = s.force_permanent_on_battlefield(0, "Shatterwing Pegasus");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4W");
    activate(&mut s, pegasus, 0);
    settle(&mut s);
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(pt_modifications(&s, late), (0, 0));
    s.set_player_mana_pool(0, "4W");
    activate(&mut s, pegasus, 0);
    settle(&mut s);
    assert_eq!(pt_modifications(&s, pegasus), (2, 2));
    assert_eq!(pt_modifications(&s, late), (1, 1));
    assert_eq!(pt_modifications(&s, enemy), (0, 0));
}

#[test]
fn surgical_precision_reads_current_toughness_or_draws_and_gains_life() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{hand, offered_targets},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{effect::Modification, game_object::Target};

    let mut s = five_color_setup(&["Surgical Precision", "Gray Ogre", "Undulating Witness"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let witness = s.force_permanent_on_battlefield(1, "Undulating Witness");
    until_end_of_turn(&mut s, ogre, Modification::pump(0, 2));
    until_end_of_turn(&mut s, witness, Modification::pump(0, -2));
    let life = s.game().state.players[0].life;
    cast(&mut s, "Surgical Precision");

    let mut draw = s.clone();
    choose_mode(&mut draw, 1);
    settle(&mut draw);
    assert_eq!(hand(&draw, 0).len(), 1);
    assert_eq!(draw.game().state.players[0].life, life + 2);

    choose_mode(&mut s, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(s.game().state.players[0].life, life + 1);
}

#[test]
fn cryotheory_adept_has_prowess_and_a_sorcery_speed_graveyard_activation() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{can_activate_card, card_of, counters_of, pt_modifications, tapped, zone_of},
        play::{activate_card, cast, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Cryotheory Adept", "Artifist Acumen", "Gray Ogre"]);
    let adept = s.force_permanent_on_battlefield(0, "Cryotheory Adept");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Artifist Acumen");
    settle(&mut s);
    assert_eq!(pt_modifications(&s, adept), (1, 1));

    let card = card_of(&s, adept);
    let dead = move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    let mut upkeep = s.clone();
    upkeep.advance_to_active_step(1, StepKind::Upkeep);
    upkeep.set_player_mana_pool(0, "3U");
    upkeep.pass_priority();
    assert!(!can_activate_card(&upkeep, dead));

    s.set_player_mana_pool(0, "3U");
    activate_card(&mut s, dead, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 0);
}

#[test]
fn divining_duelist_selects_tap_untap_or_loot_at_trigger_placement() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::{tapped, zone_of},
        play::{cast, choose_mode, resolve_top, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Divining Duelist", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let drawn = pin_top(&mut s, &["Forest"])[0];
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Divining Duelist");
    resolve_top(&mut s);

    let mut loot = s.clone();
    choose_mode(&mut loot, 2);
    settle(&mut loot);
    assert_eq!(zone_of(&loot, drawn), Some(ZoneType::Graveyard));

    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Divining Duelist");
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!tapped(&s, ogre));
}

#[test]
fn icy_reception_accepts_either_spell_type_and_suspends_for_its_controllers_payment() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, move_from_library, move_to_hand},
        inspect::{offered_targets, stack_spell_card, zone_of},
        play::{cast_card, choose, choose_mode, resolve_top, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    for (name, supply) in [("Gray Ogre", "5R"), ("Ajani Resolute", "4W")] {
        let mut s = five_color_unfunded_setup(&["Icy Reception", name]);
        s.advance_to_active_step(1, StepKind::Main);
        clear_hand(&mut s, 1);
        s.set_player_mana_pool(0, "1U");
        s.set_player_mana_pool(1, supply);
        let spell = move_from_library(&mut s, 1, name, ZoneType::Hand);
        let icy = move_to_hand(&mut s, "Icy Reception");
        cast_card(&mut s, spell);
        s.pass_priority();
        cast_card(&mut s, icy);
        choose_mode(&mut s, 0);
        let stack_card = stack_spell_card(&s, name);
        assert_eq!(offered_targets(&s), [Target::StackSpell(stack_card)]);
        assert!(s.choose_target(Target::StackSpell(stack_card)));
        resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(s.game().state.players[1].mana_pool.total(), 3);
        let mut declined = s.clone();
        choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
        settle(&mut declined);
        assert_eq!(zone_of(&declined, spell), Some(ZoneType::Graveyard));

        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        settle(&mut s);
        assert_eq!(s.game().state.players[1].mana_pool.total(), 0);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Battlefield));
    }
}

#[test]
fn precise_redaction_counters_white_or_black_spells() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, move_from_library, move_to_hand},
        inspect::{offered_targets, stack_spell_card, zone_of},
        play::{cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    for (name, supply) in [("Flickering Hound", "3W"), ("Rank Rat", "1B")] {
        let mut s = five_color_unfunded_setup(&["Precise Redaction", name]);
        s.advance_to_active_step(1, StepKind::Main);
        clear_hand(&mut s, 1);
        s.set_player_mana_pool(0, "1U");
        s.set_player_mana_pool(1, supply);
        let spell = move_from_library(&mut s, 1, name, ZoneType::Hand);
        let redaction = move_to_hand(&mut s, "Precise Redaction");
        cast_card(&mut s, spell);
        s.pass_priority();
        cast_card(&mut s, redaction);
        let stack_card = stack_spell_card(&s, name);
        assert_eq!(offered_targets(&s), [Target::StackSpell(stack_card)]);
        assert!(s.choose_target(Target::StackSpell(stack_card)));
        settle(&mut s);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    }
}

#[test]
fn sphinx_of_false_conclusions_copies_its_last_known_printing_once() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, observed},
        play::{bolt, cast, settle},
    };
    use managym::state::card::Keyword;

    let name = "Sphinx of False Conclusions";
    let mut s = five_color_setup(&[name, "Lightning Bolt"]);
    cast(&mut s, name);
    settle(&mut s);
    let original = s.battlefield_permanents_named(0, name)[0];
    bolt(&mut s, original);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    let [copy] = s.battlefield_permanents_named(0, name)[..] else {
        panic!("the nontoken Sphinx creates one copy");
    };
    assert_ne!(copy, original);
    assert!(observed(&s, copy).is_token);
    let stats = s.game().characteristics(copy);
    assert_eq!((stats.power, stats.toughness), (4, 2));
    assert!(stats.keywords.has(Keyword::Flying));
    assert_eq!(counters(&s, copy), 0);
    bolt(&mut s, copy);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.battlefield_permanents_named(0, name).is_empty());
}

#[test]
fn undulating_witness_pumps_twice_and_cycles_a_separate_hand_copy() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{offered_cards, pt_modifications, zone_of},
        play::{activate, activate_card, pass_until, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let name = "Undulating Witness";
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let witness = s.force_permanent_on_battlefield(0, name);
    for _ in 0..2 {
        activate(&mut s, witness, 0);
        settle(&mut s);
    }
    assert_eq!(pt_modifications(&s, witness), (2, -2));

    let hand = move_to_hand(&mut s, name);
    let hand_ability = s.game().state[hand]
        .activated_abilities
        .iter()
        .position(|ability| ability.zone == managym::state::card::ActivationZone::Hand)
        .unwrap();
    s.set_player_mana_pool(0, "2");
    activate_card(&mut s, hand, hand_ability);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let cards = offered_cards(&s);
    assert!(!cards.is_empty());
    assert!(cards
        .iter()
        .all(|&card| s.game().state[card].types.is_land()));
    let basic = cards[0];
    select_card(&mut s, basic);
    settle(&mut s);
    assert_eq!(zone_of(&s, hand), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, basic), Some(ZoneType::Hand));
}

#[test]
fn cast_away_doubt_draws_two_then_deals_noncombat_damage_to_both_players() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{cast, settle},
    };

    let mut s = five_color_setup(&["Cast Away Doubt"]);
    cast(&mut s, "Cast Away Doubt");
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
    for (seat, player) in s.game().state.players.iter().enumerate() {
        assert_eq!(player.life, 18);
        assert_eq!(s.game().state.turn.history[seat].noncombat_damage_taken, 2);
    }
}

#[test]
fn rampart_hunter_can_pump_an_opposing_creature_and_grant_deathtouch() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, pt_modifications},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{card::Keyword, game_object::Target};

    let mut s = five_color_setup(&["Rampart Hunter", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "3B");
    cast(&mut s, "Rampart Hunter");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pt_modifications(&s, ogre), (2, 2));
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
}

#[test]
fn rank_rat_leaves_the_discard_choice_with_the_opponent() {
    use crate::support::{
        game::{five_color_setup, move_from_library, move_to_hand},
        inspect::{hand, zone_of},
        play::{cast, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Rank Rat"]);
    let keep = move_from_library(&mut s, 1, "Plains", ZoneType::Hand);
    let discard = move_from_library(&mut s, 1, "Island", ZoneType::Hand);
    let ours = move_to_hand(&mut s, "Forest");
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Rank Rat");
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    select_card(&mut s, discard);
    settle(&mut s);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 1), [keep]);
    assert_eq!(hand(&s, 0), [ours]);
}

#[test]
fn screeching_soulbreaker_deals_noncombat_damage_and_gains_life_on_attack() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, settle},
    };

    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Screeching Soulbreaker"]);
    let singer = s.force_permanent_on_battlefield(0, "Screeching Soulbreaker");
    clear_summoning_sickness(&mut s, singer);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, singer);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].life, 21);
    assert_eq!(s.game().state.players[1].life, 19);
    assert_eq!(s.game().state.turn.history[1].noncombat_damage_taken, 1);
}

#[test]
fn artifist_acumen_grants_first_strike_and_draws_after_chandras_emberling_triggers() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, hand, keywords},
        play::{cast, resolve_top, settle},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Artifist Acumen", "Chandra's Emberling", "Gray Ogre"]);
    let emberling = s.force_permanent_on_battlefield(0, "Chandra's Emberling");
    let opposing = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(keywords(&s, emberling).has(Keyword::Haste));
    cast(&mut s, "Artifist Acumen");
    resolve_top(&mut s);
    assert_eq!(counters(&s, emberling), 1);
    assert!(hand(&s, 0).is_empty());
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    assert!(keywords(&s, emberling).has(Keyword::FirstStrike));
    assert!(!keywords(&s, opposing).has(Keyword::FirstStrike));
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(counters(&s, emberling), 1);
    let late = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(!keywords(&s, late).has(Keyword::FirstStrike));
}

#[test]
fn craterclaw_colossus_counts_itself_and_locks_the_bonus_at_resolution() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, keywords},
        play::{cast, settle},
    };
    use managym::state::{card::Keyword, zone::ZoneType};

    let mut s = five_color_setup(&["Craterclaw Colossus", "Gray Ogre", "Wrecking Gecko"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let gecko = s.force_permanent_on_battlefield(0, "Wrecking Gecko");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4RRR");
    cast(&mut s, "Craterclaw Colossus");
    settle(&mut s);
    let colossus = s.battlefield_permanents_named(0, "Craterclaw Colossus")[0];
    let power = |s: &Scenario, id| s.game().characteristics(id).power;
    assert_eq!((power(&s, ogre), power(&s, colossus)), (4, 7));
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert!(keywords(&s, colossus).has(Keyword::Haste));
    assert_eq!(power(&s, enemy), 2);
    assert!(!keywords(&s, enemy).has(Keyword::Trample));

    let card = card_of(&s, gecko);
    s.game_mut().move_object(card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(power(&s, ogre), 4);
}

#[test]
fn eardrum_rattler_checks_power_on_announcement_and_resolution_only() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, until_end_of_turn},
        inspect::offered_targets,
        play::{activate, settle},
    };
    use managym::state::{effect::Modification, game_object::Target};

    let mut s = five_color_setup(&["Eardrum Rattler", "Gray Ogre", "Wrecking Gecko"]);
    let rattler = s.force_permanent_on_battlefield(0, "Eardrum Rattler");
    clear_summoning_sickness(&mut s, rattler);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Wrecking Gecko");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, rattler, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));

    let mut grown = s.clone();
    until_end_of_turn(&mut grown, ogre, Modification::pump(1, 0));
    settle(&mut grown);
    assert!(!grown.game().cant_be_blocked(ogre));

    settle(&mut s);
    assert!(s.game().cant_be_blocked(ogre));
    until_end_of_turn(&mut s, ogre, Modification::pump(1, 0));
    assert!(s.game().cant_be_blocked(ogre));
}

#[test]
fn heartstring_puller_creates_a_colorless_cadet() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{cast, settle},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Heartstring Puller"]);
    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Heartstring Puller");
    settle(&mut s);
    let puller = s.battlefield_permanents_named(0, "Heartstring Puller")[0];
    assert!(keywords(&s, puller).has(Keyword::Trample));
    let [cadet] = s.battlefield_permanents_named(0, "Cadet")[..] else {
        panic!("one Cadet")
    };
    let stats = s.game().characteristics(cadet);
    assert_eq!((stats.power, stats.toughness), (2, 2));
    assert!(stats.colors.is_empty());
    assert!(crate::support::inspect::observed(&s, cadet).is_token);
}

#[test]
fn skilled_battlecarver_strikes_first_only_on_its_controllers_turn() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, settle},
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};

    let mut s = five_color_setup(&["Skilled Battlecarver"]);
    let carver = s.force_permanent_on_battlefield(0, "Skilled Battlecarver");
    assert!(keywords(&s, carver).has(Keyword::FirstStrike));
    for _ in 0..2 {
        s.set_player_mana_pool(0, "1R");
        activate(&mut s, carver, 0);
        settle(&mut s);
    }
    assert_eq!(s.game().characteristics(carver).power, 4);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, carver).has(Keyword::FirstStrike));
    assert_eq!(s.game().characteristics(carver).power, 2);
}

#[test]
fn bestial_incursion_flashes_back_for_a_second_beast_then_exiles() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, now, zone_of},
        play::{cast, cast_card, settle},
    };
    use managym::state::{card::Keyword, zone::ZoneType};

    let mut s = five_color_setup(&["Bestial Incursion"]);
    s.set_player_mana_pool(0, "3G");
    let spell = cast(&mut s, "Bestial Incursion");
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "5G");
    let flashback = now(&s, spell);
    cast_card(&mut s, flashback);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
    let beasts = s.battlefield_permanents_named(0, "Beast Token");
    assert_eq!(beasts.len(), 2);
    for beast in beasts {
        let stats = s.game().characteristics(beast);
        assert_eq!((stats.power, stats.toughness), (4, 4));
        assert!(keywords(&s, beast).has(Keyword::Trample));
    }
}

#[test]
fn flourishing_grapple_strips_indestructible_before_its_bite_and_keeps_clauses_apart() {
    use crate::support::{
        game::{five_color_setup, move_card, until_end_of_turn},
        inspect::{card_of, keywords, offered_targets, permanent_of, zone_of},
        play::{cast, settle},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::Target,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Flourishing Grapple",
        "Shatterwing Pegasus",
        "Simulacrum Shaper",
        "Wrecking Gecko",
    ]);
    let pegasus = s.force_permanent_on_battlefield(1, "Shatterwing Pegasus");
    s.force_permanent_on_battlefield(1, "Simulacrum Shaper");
    let gecko = s.force_permanent_on_battlefield(0, "Wrecking Gecko");
    until_end_of_turn(
        &mut s,
        pegasus,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    let pegasus_card = card_of(&s, pegasus);
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Flourishing Grapple");
    assert_eq!(offered_targets(&s), [Target::Permanent(pegasus)]);
    assert!(s.choose_target(Target::Permanent(pegasus)));
    assert_eq!(offered_targets(&s), [Target::Permanent(gecko)]);
    assert!(s.choose_target(Target::Permanent(gecko)));

    let mut no_grappler = s.clone();
    let gecko_card = card_of(&no_grappler, gecko);
    move_card(&mut no_grappler, gecko_card, ZoneType::Hand);
    settle(&mut no_grappler);
    assert!(!keywords(&no_grappler, pegasus).has(Keyword::Flying));
    assert!(permanent_of(&no_grappler, pegasus_card).is_some());

    settle(&mut s);
    assert_eq!(zone_of(&s, pegasus_card), Some(ZoneType::Graveyard));
}

#[test]
fn restore_with_empathy_returns_only_permanent_cards_and_gains_four() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{offered_targets, zone_of},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Restore with Empathy", "Gray Ogre", "Bestial Incursion"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Bestial Incursion");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let life = s.life(0);
    s.set_player_mana_pool(0, "2G");
    cast(&mut s, "Restore with Empathy");
    assert_eq!(offered_targets(&s), [Target::GraveyardCard(ogre)]);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(s.life(0), life + 4);
}

#[test]
fn simulacrum_shaper_may_fetch_a_tapped_basic_and_draws_when_it_dies() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{hand, library, library_card, mode_labels, permanent_of, tapped},
        play::{bolt, choose_mode, pass_until, select_card, settle},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&["Simulacrum Shaper", "Lightning Bolt"]);
    let shaper = put_onto_battlefield(&mut s, 0, "Simulacrum Shaper");
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(mode_labels(&s), ["Search your library", "Decline"]);
    let order = library(&s, 0);
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(library(&decline, 0), order);

    choose_mode(&mut s, 0);
    let forest = library_card(&s, 0, "Forest");
    select_card(&mut s, forest);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, forest).unwrap()));

    let cards = hand(&s, 0).len();
    bolt(&mut s, shaper);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

#[test]
fn sureshot_sower_discards_itself_from_hand_to_destroy_a_flier() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{card_of, offered_targets, zone_of},
        play::{activate_card, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Sureshot Sower", "Shatterwing Pegasus", "Gray Ogre"]);
    let pegasus = s.force_permanent_on_battlefield(1, "Shatterwing Pegasus");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let pegasus_card = card_of(&s, pegasus);
    let sower = force_new_card_in_hand(&mut s, 0, "Sureshot Sower");
    s.set_player_mana_pool(0, "3G");
    activate_card(&mut s, sower, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(pegasus)]);
    assert!(s.choose_target(Target::Permanent(pegasus)));
    assert_eq!(zone_of(&s, sower), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, pegasus_card), Some(ZoneType::Graveyard));
}

#[test]
fn tethermages_advantage_untaps_unless_a_stun_counter_takes_its_place() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, keywords, tapped},
        play::{cast, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, permanent::CounterKind};

    for stunned in [false, true] {
        let mut s = five_color_setup(&["Tethermage's Advantage", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
        if stunned {
            set_counters(&mut s, ogre, CounterKind::Stun, 1);
        }
        s.set_player_mana_pool(0, "G");
        cast(&mut s, "Tethermage's Advantage");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        let stats = s.game().characteristics(ogre);
        assert_eq!((stats.power, stats.toughness), (4, 4));
        assert!(keywords(&s, ogre).has(Keyword::Reach));
        assert_eq!(tapped(&s, ogre), stunned);
        assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 0);
    }
}

#[test]
fn vinelasher_adept_grows_a_target_and_landcycles_from_hand() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{counters, library_card, zone_of},
        play::{activate_card, cast, pass_until, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Vinelasher Adept", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4GG");
    cast(&mut s, "Vinelasher Adept");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 3);

    let adept = force_new_card_in_hand(&mut s, 0, "Vinelasher Adept");
    s.set_player_mana_pool(0, "2");
    activate_card(&mut s, adept, 0);
    assert_eq!(zone_of(&s, adept), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    let forest = library_card(&s, 0, "Forest");
    select_card(&mut s, forest);
    settle(&mut s);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Hand));
}

#[test]
fn wrecking_gecko_pumps_with_trample() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, settle},
    };
    use managym::state::card::{Keyword, StaticAbility};

    let mut s = five_color_setup(&["Wrecking Gecko"]);
    let gecko = s.force_permanent_on_battlefield(0, "Wrecking Gecko");
    assert!(s
        .game()
        .characteristics(gecko)
        .static_abilities
        .iter()
        .any(|ability| matches!(ability, StaticAbility::Ward(_))));
    s.set_player_mana_pool(0, "6GG");
    activate(&mut s, gecko, 0);
    settle(&mut s);
    let stats = s.game().characteristics(gecko);
    assert_eq!((stats.power, stats.toughness), (9, 9));
    assert!(keywords(&s, gecko).has(Keyword::Trample));
}

#[test]
fn aerid_konstrari_counts_the_heartwood_its_ability_just_made() {
    use crate::support::{
        game::five_color_setup,
        inspect::card_of,
        play::{activate, cast, move_and_settle, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Aerid Konstrari"]);
    s.set_player_mana_pool(0, "1RGG");
    cast(&mut s, "Aerid Konstrari");
    settle(&mut s);
    let aerid = s.battlefield_permanents_named(0, "Aerid Konstrari")[0];
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        1
    );
    s.set_player_mana_pool(0, "6");
    activate(&mut s, aerid, 0);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        2
    );
    assert_eq!(s.game().characteristics(aerid).power, 7);

    let card = card_of(&s, aerid);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        3
    );
}

#[test]
fn blessed_ghoul_returns_from_the_graveyard_with_either_hybrid_half() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{keywords, zone_of},
        play::{activate_card, settle},
    };
    use managym::state::{card::Keyword, zone::ZoneType};

    for supply in ["2W", "2B"] {
        let mut s = five_color_setup(&["Blessed Ghoul"]);
        let ghoul = plant_in_graveyard(&mut s, 0, "Blessed Ghoul");
        s.set_player_mana_pool(0, supply);
        activate_card(&mut s, ghoul, 0);
        settle(&mut s);
        assert_eq!(zone_of(&s, ghoul), Some(ZoneType::Hand));
    }
    let mut s = five_color_setup(&["Blessed Ghoul"]);
    let ghoul = s.force_permanent_on_battlefield(0, "Blessed Ghoul");
    assert!(keywords(&s, ghoul).has(Keyword::Lifelink));
}

#[test]
fn charge_the_sanctum_pumps_the_team_or_empowers_one_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, keywords},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, game_object::Target};

    let mut s = five_color_setup(&["Charge the Sanctum", "Gray Ogre", "Wrecking Gecko"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let gecko = s.force_permanent_on_battlefield(0, "Wrecking Gecko");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");

    let mut team = s.clone();
    cast(&mut team, "Charge the Sanctum");
    choose_mode(&mut team, 0);
    settle(&mut team);
    let power = |s: &Scenario, id| s.game().characteristics(id).power;
    assert_eq!(
        (power(&team, ogre), power(&team, gecko), power(&team, enemy)),
        (4, 7, 2)
    );

    cast(&mut s, "Charge the Sanctum");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    let stats = s.game().characteristics(enemy);
    assert_eq!((stats.power, stats.toughness), (5, 3));
    assert_eq!(counters(&s, enemy), 1);
    assert!(keywords(&s, enemy).has(Keyword::FirstStrike));
    assert_eq!(power(&s, ogre), 2);
}

#[test]
fn ferocity_of_the_hunt_returns_the_enchanted_card_tapped_to_its_owner() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, keywords, permanent, permanent_of, tapped, zone_of},
        play::{bolt, cast, settle},
    };
    use managym::state::{
        card::Keyword,
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Ferocity of the Hunt", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "1G");
    let aura = cast(&mut s, "Ferocity of the Hunt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));

    bolt(&mut s, ogre);
    settle(&mut s);
    let returned = permanent_of(&s, card).expect("the card returns");
    assert!(tapped(&s, returned));
    assert_eq!(permanent(&s, returned).controller, PlayerId(1));
    assert_eq!(s.game().characteristics(returned).power, 2);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
}

#[test]
fn ferocity_of_the_hunt_returns_nothing_for_a_token() {
    use crate::support::{
        game::five_color_setup,
        play::{bolt, cast, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[
        "Ferocity of the Hunt",
        "Heartstring Puller",
        "Lightning Bolt",
    ]);
    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Heartstring Puller");
    settle(&mut s);
    let cadet = s.battlefield_permanents_named(0, "Cadet")[0];
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Ferocity of the Hunt");
    assert!(s.choose_target(Target::Permanent(cadet)));
    settle(&mut s);
    bolt(&mut s, cadet);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Cadet").is_empty());
}

#[test]
fn frostbite_pyromental_draws_on_combat_damage_and_is_sacrificed_at_end_step() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, hand, zone_of},
        play::{attack_with, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Frostbite Pyromental"]);
    let pyro = s.force_permanent_on_battlefield(0, "Frostbite Pyromental");
    let card = card_of(&s, pyro);
    s.advance_to_step(StepKind::DeclareAttackers);
    let (life, cards) = (s.life(1), hand(&s, 0).len());
    attack_with(&mut s, pyro);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.life(1), life - 4);
    assert_eq!(hand(&s, 0).len(), cards + 2);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn konstrari_charm_burns_fliers_grows_a_creature_or_adds_colorless() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, counters, keywords, offered_targets, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Konstrari Charm", "Shatterwing Pegasus", "Gray Ogre"]);
    let pegasus = s.force_permanent_on_battlefield(1, "Shatterwing Pegasus");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "RG");

    let mut burn = s.clone();
    cast(&mut burn, "Konstrari Charm");
    choose_mode(&mut burn, 0);
    assert_eq!(offered_targets(&burn), [Target::Permanent(pegasus)]);
    let pegasus_card = card_of(&burn, pegasus);
    assert!(burn.choose_target(Target::Permanent(pegasus)));
    settle(&mut burn);
    assert_eq!(zone_of(&burn, pegasus_card), Some(ZoneType::Graveyard));

    let mut grow = s.clone();
    cast(&mut grow, "Konstrari Charm");
    choose_mode(&mut grow, 1);
    assert!(grow.choose_target(Target::Permanent(ogre)));
    settle(&mut grow);
    assert_eq!(counters(&grow, ogre), 2);
    assert!(keywords(&grow, ogre).has(Keyword::Trample));

    s.allow_priority_floats();
    cast(&mut s, "Konstrari Charm");
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 3);
}

#[test]
fn stingerquill_charm_hastes_only_the_cadet_it_creates() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{cast, choose_mode, settle, target_opponent},
    };
    use managym::state::{card::Keyword, game_object::Target};

    let mut s = five_color_setup(&["Stingerquill Charm", "Heartstring Puller", "Gray Ogre"]);
    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Heartstring Puller");
    settle(&mut s);
    let old = s.battlefield_permanents_named(0, "Cadet")[0];
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");

    let mut burn = s.clone();
    burn.set_player_mana_pool(0, "BR");
    let life = burn.life(1);
    cast(&mut burn, "Stingerquill Charm");
    choose_mode(&mut burn, 0);
    target_opponent(&mut burn);
    settle(&mut burn);
    assert_eq!(burn.life(1), life - 3);

    let mut arm = s.clone();
    arm.set_player_mana_pool(0, "BR");
    cast(&mut arm, "Stingerquill Charm");
    choose_mode(&mut arm, 1);
    assert!(arm.choose_target(Target::Permanent(ogre)));
    settle(&mut arm);
    assert!(keywords(&arm, ogre).has(Keyword::FirstStrike));
    assert!(keywords(&arm, ogre).has(Keyword::Deathtouch));

    s.set_player_mana_pool(0, "BR");
    cast(&mut s, "Stingerquill Charm");
    choose_mode(&mut s, 2);
    settle(&mut s);
    let cadets = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(cadets.len(), 2);
    let new = *cadets.iter().find(|&&c| c != old).unwrap();
    assert!(keywords(&s, new).has(Keyword::Haste));
    assert!(!keywords(&s, old).has(Keyword::Haste));
}

#[test]
fn stinging_vitriol_burns_and_strips_a_nonland_card_from_the_same_opponent() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand},
        inspect::{hand, offered_cards, offered_targets, zone_of},
        play::{cast, select_card, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Stinging Vitriol", "Gray Ogre"]);
    clear_hand(&mut s, 1);
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let forest = force_new_card_in_hand(&mut s, 1, "Forest");
    let life = s.life(1);
    s.set_player_mana_pool(0, "BR");
    cast(&mut s, "Stinging Vitriol");
    assert_eq!(offered_targets(&s), [Target::Player(PlayerId(1))]);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(1), life - 2);
    assert_eq!(offered_cards(&s), [ogre]);
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 1), [forest]);
}

#[test]
fn theorix_charm_taxes_a_noncreature_spell() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, move_from_library, move_to_hand},
        inspect::{offered_targets, stack_spell_card, zone_of},
        play::{cast_card, choose, choose_mode, resolve_top, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&["Theorix Charm", "Bestial Incursion"]);
    s.advance_to_active_step(1, StepKind::Main);
    clear_hand(&mut s, 1);
    s.set_player_mana_pool(0, "UB");
    s.set_player_mana_pool(1, "3G");
    let spell = move_from_library(&mut s, 1, "Bestial Incursion", ZoneType::Hand);
    let charm = move_to_hand(&mut s, "Theorix Charm");
    cast_card(&mut s, spell);
    s.pass_priority();
    cast_card(&mut s, charm);
    choose_mode(&mut s, 0);
    let stack_card = stack_spell_card(&s, "Bestial Incursion");
    assert_eq!(offered_targets(&s), [Target::StackSpell(stack_card)]);
    assert!(s.choose_target(Target::StackSpell(stack_card)));
    resolve_top(&mut s);
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert!(s.battlefield_permanents_named(1, "Beast Token").is_empty());
}

#[test]
fn theorix_charm_shrinks_or_mills_three_then_draws() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, hand, library, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Theorix Charm", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "UB");
    let mut shrink = s.clone();
    let card = card_of(&shrink, ogre);
    cast(&mut shrink, "Theorix Charm");
    choose_mode(&mut shrink, 1);
    assert!(shrink.choose_target(Target::Permanent(ogre)));
    settle(&mut shrink);
    assert_eq!(zone_of(&shrink, card), Some(ZoneType::Graveyard));

    cast(&mut s, "Theorix Charm");
    choose_mode(&mut s, 2);
    let (cards, deck) = (hand(&s, 0).len(), library(&s, 0));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    assert_eq!(library(&s, 0)[..], deck[..deck.len() - 4]);
    for milled in &deck[deck.len() - 3..] {
        assert_eq!(zone_of(&s, *milled), Some(ZoneType::Graveyard));
    }
}

#[test]
fn twisted_fates_counters_resolve_even_when_the_destroy_target_is_gone() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, counters, zone_of},
        play::{cast, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Twisted Fates", "Gray Ogre", "Shatterwing Pegasus"]);
    let pegasus = s.force_permanent_on_battlefield(1, "Shatterwing Pegasus");
    let pegasus_card = card_of(&s, pegasus);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2WWB");
    cast(&mut s, "Twisted Fates");
    assert!(s.choose_target(Target::Permanent(pegasus)));
    assert!(s.choose_target(Target::Player(PlayerId(0))));

    let mut fled = s.clone();
    move_card(&mut fled, pegasus_card, ZoneType::Hand);
    settle(&mut fled);
    assert_eq!((counters(&fled, mine), counters(&fled, theirs)), (1, 0));

    settle(&mut s);
    assert_eq!(zone_of(&s, pegasus_card), Some(ZoneType::Graveyard));
    assert_eq!((counters(&s, mine), counters(&s, theirs)), (1, 0));
}

#[test]
fn vigorbloom_charm_protects_draws_or_grows_then_fights() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, counters, hand, keywords, offered_targets, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Vigorbloom Charm", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "GW");

    let mut protect = s.clone();
    cast(&mut protect, "Vigorbloom Charm");
    choose_mode(&mut protect, 0);
    assert!(!offered_targets(&protect).contains(&Target::Permanent(giant)));
    assert!(protect.choose_target(Target::Permanent(ogre)));
    settle(&mut protect);
    let ogre_keywords = keywords(&protect, ogre);
    assert!(ogre_keywords.has(Keyword::Hexproof) && ogre_keywords.has(Keyword::Indestructible));

    let mut draw = s.clone();
    let (cards, life) = (hand(&draw, 0).len(), draw.life(0));
    cast(&mut draw, "Vigorbloom Charm");
    choose_mode(&mut draw, 1);
    settle(&mut draw);
    assert_eq!((hand(&draw, 0).len(), draw.life(0)), (cards + 1, life + 3));

    cast(&mut s, "Vigorbloom Charm");
    choose_mode(&mut s, 2);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(offered_targets(&s), [Target::Permanent(giant)]);
    assert!(s.choose_target(Target::Permanent(giant)));

    // The counter needs only its own target; the fight needs both.
    let mut fled = s.clone();
    let giant_card = card_of(&fled, giant);
    move_card(&mut fled, giant_card, ZoneType::Hand);
    settle(&mut fled);
    assert_eq!(counters(&fled, ogre), 1);
    assert_eq!(
        fled.game().state.permanents[ogre].as_ref().unwrap().damage,
        0
    );

    let giant_card = card_of(&s, giant);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 2);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));
}

#[test]
fn afterthought_sentry_flies_on_demand_and_exiles_up_to_one_graveyard_card() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, plant_in_graveyard},
        inspect::{keywords, offered_targets, zone_of},
        play::{activate, attack_with, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Afterthought Sentry", "Gray Ogre"]);
    let sentry = s.force_permanent_on_battlefield(0, "Afterthought Sentry");
    clear_summoning_sickness(&mut s, sentry);
    let theirs = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let ours = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, sentry, 0);
    settle(&mut s);
    assert!(keywords(&s, sentry).has(Keyword::Flying));

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, sentry);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::GraveyardCard(theirs)));
    assert!(targets.contains(&Target::GraveyardCard(ours)));

    let mut none = s.clone();
    let stop = none
        .action_space()
        .actions
        .iter()
        .position(|a| !matches!(a, Action::ChooseTarget { .. }))
        .expect("up to one target may choose none");
    none.step_action(stop);
    settle(&mut none);
    assert_eq!(zone_of(&none, theirs), Some(ZoneType::Graveyard));

    assert!(s.choose_target(Target::GraveyardCard(theirs)));
    settle(&mut s);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, ours), Some(ZoneType::Graveyard));
}

#[test]
fn archive_arbiter_destroys_a_noncreature_nonland_permanent_or_gains_four() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, offered_targets, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Archive Arbiter", "Murmuring Volume", "Gray Ogre"]);
    let volume = s.force_permanent_on_battlefield(1, "Murmuring Volume");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "6");
    cast(&mut s, "Archive Arbiter");
    s.pass_priority();
    s.pass_priority();

    let mut life = s.clone();
    let before = life.life(0);
    choose_mode(&mut life, 1);
    settle(&mut life);
    assert_eq!(life.life(0), before + 4);

    choose_mode(&mut s, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(volume)]);
    let card = card_of(&s, volume);
    assert!(s.choose_target(Target::Permanent(volume)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn murmuring_volume_taps_for_any_color_or_loots_but_not_both() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{can_activate, hand, tapped, zone_of},
        play::{activate, choose, settle, tap_for_mana},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };

    let mut s = five_color_setup(&["Murmuring Volume", "Gray Ogre"]);
    let volume = s.force_permanent_on_battlefield(0, "Murmuring Volume");
    let pitched = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);

    // One {T}: tapping for mana leaves nothing to loot with.
    let mut mana = s.clone();
    mana.set_player_mana_pool(0, "");
    mana.allow_priority_floats();
    tap_for_mana(&mut mana, volume);
    assert_eq!(mana.game().state.players[0].mana_pool.total(), 1);
    mana.set_player_mana_pool(0, "2");
    assert!(!can_activate(&mana, volume));

    s.set_player_mana_pool(0, "2");
    let cards = hand(&s, 0).len();
    activate(&mut s, volume, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == pitched),
    );
    assert_eq!(zone_of(&s, pitched), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
    assert!(tapped(&s, volume));
}

#[test]
fn rescue_girl_returns_another_permanent_only_on_her_controllers_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{can_activate, card_of, offered_targets, zone_of},
        play::{activate, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Rescue Girl, First Responder", "Gray Ogre"]);
    let girl = s.force_permanent_on_battlefield(0, "Rescue Girl, First Responder");
    clear_summoning_sickness(&mut s, girl);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");

    let mut theirs = s.clone();
    theirs.advance_to_active_step(1, StepKind::Main);
    theirs.pass_priority();
    assert!(!can_activate(&theirs, girl));

    activate(&mut s, girl, 0);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(!targets.contains(&Target::Permanent(girl)));
    assert!(targets
        .iter()
        .all(|t| matches!(t, Target::Permanent(id) if s.game().state.permanents[*id].as_ref().unwrap().controller.0 == 0)));
    let card = card_of(&s, ogre);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

#[test]
fn arni_humble_scribe_loots_and_untaps_only_for_nontoken_creatures() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{hand, tapped},
        play::{activate, bolt, cast, settle},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&[
        "Arni, Humble Scribe",
        "Gray Ogre",
        "Saheeli, Jewel of Avishkar",
        "Lightning Bolt",
    ]);
    let arni = s.force_permanent_on_battlefield(0, "Arni, Humble Scribe");
    clear_summoning_sickness(&mut s, arni);
    s.force_permanent_on_battlefield(0, "Saheeli, Jewel of Avishkar");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let cards = hand(&s, 0).len();
    activate(&mut s, arni, 0);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    s.step_action(0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
    assert!(tapped(&s, arni));

    // Saheeli's Thopter is a token creature: Arni stays tapped.
    bolt(&mut s, enemy);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Thopter Token").len(), 1);
    assert!(tapped(&s, arni));

    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(!tapped(&s, arni));
}

#[test]
fn hapatra_stuns_a_tapped_opponent_creature_and_untap_spends_the_counter() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, offered_targets, tapped},
        play::{activate, cast, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&["Hapatra, the Desert Frost", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "3U");
    cast(&mut s, "Hapatra, the Desert Frost");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(offered_targets(&s), [Target::Permanent(theirs)]);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(tapped(&s, theirs) && !tapped(&s, mine));
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 1);

    let hapatra = s.battlefield_permanents_named(0, "Hapatra, the Desert Frost")[0];
    s.set_player_mana_pool(0, "2U");
    activate(&mut s, hapatra, 0);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(tapped(&s, theirs));
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 0);
}

#[test]
fn ruric_thar_prowesses_twice_and_draws_when_an_opponent_targets_it() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::hand,
        play::{cast_card, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};

    let mut s = five_color_setup(&["Ruric Thar, Biomagus", "Lightning Bolt"]);
    let ruric = s.force_permanent_on_battlefield(0, "Ruric Thar, Biomagus");
    let cards = hand(&s, 0).len();
    let card = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ruric)));
    settle(&mut s);
    let stats = s.game().characteristics(ruric);
    assert_eq!((stats.power, stats.toughness), (6, 8));
    assert_eq!(hand(&s, 0).len(), cards);

    s.advance_to_active_step(1, StepKind::Main);
    let cards = hand(&s, 0).len();
    s.set_player_mana_pool(1, "R");
    let card = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ruric)));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

#[test]
fn yargle_goliath_of_otaria_is_a_legendary_three_nine() {
    use crate::support::game::five_color_setup;

    let mut s = five_color_setup(&["Yargle, Goliath of Otaria"]);
    let yargle = s.force_permanent_on_battlefield(0, "Yargle, Goliath of Otaria");
    let stats = s.game().characteristics(yargle);
    assert_eq!((stats.power, stats.toughness), (3, 9));
    assert!(stats.is_legendary);
}

#[test]
fn arni_renowned_champion_gains_each_entering_creatures_power() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&[
        "Arni, Renowned Champion",
        "Hill Giant",
        "Kiora of Fire and Ashes",
    ]);
    let arni = s.force_permanent_on_battlefield(0, "Arni, Renowned Champion");
    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Hill Giant");
    settle(&mut s);
    assert_eq!(s.game().characteristics(arni).power, 4);
    // Kiora (2 power) and her 5/5 Dragon token each count.
    s.set_player_mana_pool(0, "4RR");
    cast(&mut s, "Kiora of Fire and Ashes");
    settle(&mut s);
    let stats = s.game().characteristics(arni);
    assert_eq!((stats.power, stats.toughness), (11, 5));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(arni).power, 1);
}

#[test]
fn kiora_of_fire_and_ashes_makes_a_dragon_on_entry_and_for_eight() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, cast, settle},
    };
    use managym::state::{card::Keyword, mana::Color};

    let mut s = five_color_setup(&["Kiora of Fire and Ashes"]);
    s.set_player_mana_pool(0, "4RR");
    cast(&mut s, "Kiora of Fire and Ashes");
    settle(&mut s);
    let kiora = s.battlefield_permanents_named(0, "Kiora of Fire and Ashes")[0];
    s.set_player_mana_pool(0, "8");
    activate(&mut s, kiora, 0);
    settle(&mut s);
    let dragons = s.battlefield_permanents_named(0, "Dragon Token");
    assert_eq!(dragons.len(), 2);
    for dragon in dragons {
        let stats = s.game().characteristics(dragon);
        assert_eq!((stats.power, stats.toughness), (5, 5));
        assert!(stats.colors.iter().eq([Color::Red].iter()));
        assert!(keywords(&s, dragon).has(Keyword::Flying));
    }
}

#[test]
fn pia_makes_a_thopter_and_pumps_by_artifacts_counted_at_resolution() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, cast, settle},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Pia, Determined Rebuilder", "Murmuring Volume", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Murmuring Volume");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Pia, Determined Rebuilder");
    settle(&mut s);
    let [thopter] = s.battlefield_permanents_named(0, "Thopter Token")[..] else {
        panic!("one Thopter")
    };
    assert!(keywords(&s, thopter).has(Keyword::Flying));
    let pia = s.battlefield_permanents_named(0, "Pia, Determined Rebuilder")[0];
    s.set_player_mana_pool(0, "5R");
    activate(&mut s, pia, 0);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    settle(&mut s);
    // Murmuring Volume and the Thopter.
    assert_eq!(s.game().characteristics(ogre).power, 4);
}

#[test]
fn samut_gives_her_controllers_creatures_haste() {
    use crate::support::{game::five_color_setup, inspect::keywords};
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Samut, Hazoret's Champion", "Gray Ogre"]);
    let samut = s.force_permanent_on_battlefield(0, "Samut, Hazoret's Champion");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(keywords(&s, samut).has(Keyword::Haste));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    assert!(!keywords(&s, theirs).has(Keyword::Haste));
}

#[test]
fn jiang_yanggu_makes_mowu_and_untaps_tokens_at_its_end_step() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, observed, tapped},
        play::{cast, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{mana::Color, permanent::CounterKind},
    };

    let mut s = five_color_setup(&["Jiang Yanggu, Never Alone", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "3G");
    cast(&mut s, "Jiang Yanggu, Never Alone");
    settle(&mut s);
    let [mowu] = s.battlefield_permanents_named(0, "Mowu")[..] else {
        panic!("one Mowu")
    };
    let stats = s.game().characteristics(mowu);
    assert_eq!((stats.power, stats.toughness), (3, 3));
    assert!(stats.colors.iter().eq([Color::Green].iter()));
    assert!(stats.is_legendary);
    assert!(observed(&s, mowu).is_token);

    for id in [mowu, ogre] {
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    let mut stunned = s.clone();
    set_counters(&mut stunned, mowu, CounterKind::Stun, 1);

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(!tapped(&s, mowu));
    assert!(tapped(&s, ogre));

    stunned.advance_to_active_step(0, StepKind::End);
    settle(&mut stunned);
    assert!(tapped(&stunned, mowu));
    assert_eq!(counters_of(&stunned, mowu, CounterKind::Stun), 0);
}

#[test]
fn marwyn_grants_her_lands_hexproof_and_returns_a_land_card() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{keywords, offered_targets, zone_of},
        play::{activate, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Marwyn, the Preserver", "Gray Ogre"]);
    let marwyn = s.force_permanent_on_battlefield(0, "Marwyn, the Preserver");
    let island = s.force_permanent_on_battlefield(0, "Island");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, marwyn, 0);
    assert_eq!(offered_targets(&s), [Target::GraveyardCard(forest)]);
    assert!(s.choose_target(Target::GraveyardCard(forest)));
    settle(&mut s);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Hand));

    assert!(keywords(&s, island).has(Keyword::Hexproof));
}

#[test]
fn yoshimaru_fights_with_another_creature_or_no_opponent_and_grows_nonlegends() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, counters, offered_targets, zone_of},
        play::{activate, cast, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Yoshimaru, Scrappy Stray", "Hill Giant", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Yoshimaru, Scrappy Stray");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(offered_targets(&s), [Target::Permanent(giant)]);
    assert!(s.choose_target(Target::Permanent(giant)));
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);

    let mut alone = s.clone();
    let stop = alone
        .action_space()
        .actions
        .iter()
        .position(|a| !matches!(a, Action::ChooseTarget { .. }))
        .expect("up to one opponent creature");
    alone.step_action(stop);
    settle(&mut alone);
    assert_eq!(
        alone.game().state.permanents[giant]
            .as_ref()
            .unwrap()
            .damage,
        0
    );

    let ogre_card = card_of(&s, ogre);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);

    let yoshimaru = s.battlefield_permanents_named(0, "Yoshimaru, Scrappy Stray")[0];
    s.set_player_mana_pool(0, "6");
    activate(&mut s, yoshimaru, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(giant)]);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(counters(&s, giant), 1);
}

#[test]
fn saheeli_makes_hasty_thopters_from_noncreature_spells() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{bolt, cast, settle},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Saheeli, Jewel of Avishkar", "Gray Ogre", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Saheeli, Jewel of Avishkar");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Thopter Token")
        .is_empty());
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
    bolt(&mut s, enemy);
    settle(&mut s);
    let [thopter] = s.battlefield_permanents_named(0, "Thopter Token")[..] else {
        panic!("one Thopter")
    };
    assert!(keywords(&s, thopter).has(Keyword::Haste));
    assert!(keywords(&s, thopter).has(Keyword::Flying));
}

#[test]
fn vraska_soul_of_stone_sculptures_obey_summoning_sickness_unless_hasted() {
    use crate::support::{
        game::five_color_setup,
        inspect::{can_activate, keywords},
        play::{bolt, settle, tap_for_mana},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&[
        "Vraska, Soul of Stone",
        "Samut, Hazoret's Champion",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Vraska, Soul of Stone");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Vigilance));
    let mut hasted = s.clone();
    bolt(&mut s, enemy);
    settle(&mut s);
    let [sculpture] = s.battlefield_permanents_named(0, "Sculpture Treasure Token")[..] else {
        panic!("one Sculpture Treasure")
    };
    assert!(keywords(&s, sculpture).has(Keyword::Vigilance));
    assert!(!can_activate(&s, sculpture));

    hasted.force_permanent_on_battlefield(0, "Samut, Hazoret's Champion");
    bolt(&mut hasted, enemy);
    settle(&mut hasted);
    let sculpture = hasted.battlefield_permanents_named(0, "Sculpture Treasure Token")[0];
    hasted.set_player_mana_pool(0, "");
    hasted.allow_priority_floats();
    tap_for_mana(&mut hasted, sculpture);
    assert_eq!(hasted.game().state.players[0].mana_pool.total(), 1);
    assert!(hasted
        .battlefield_permanents_named(0, "Sculpture Treasure Token")
        .is_empty());
}

#[test]
fn vraska_the_cutting_glare_needs_six_lands_and_pays_the_targets_controller() {
    use crate::support::{
        game::{five_color_setup, force_lands, until_end_of_turn},
        inspect::offered_targets,
        play::{cast, settle},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::Target,
    };

    let mut s = five_color_setup(&["Vraska, the Cutting Glare", "Gray Ogre"]);
    force_lands(&mut s, 0, "Forest", 5);
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        enemy,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    s.set_player_mana_pool(0, "BBG");

    // Five lands: the intervening "if" stops the trigger (CR 603.4).
    let mut five = s.clone();
    cast(&mut five, "Vraska, the Cutting Glare");
    settle(&mut five);
    assert!(five
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());

    force_lands(&mut s, 0, "Forest", 1);
    cast(&mut s, "Vraska, the Cutting Glare");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(offered_targets(&s), [Target::Permanent(enemy)]);
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    // Indestructible survives, and its controller still gets the Treasure.
    assert!(s.game().state.permanents[enemy].is_some());
    assert_eq!(s.battlefield_permanents_named(1, "Treasure Token").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
}

#[test]
fn traxos_stays_tapped_and_untaps_once_per_artifact_or_creature_spell() {
    use crate::support::{
        game::five_color_setup,
        inspect::tapped,
        play::{cast, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&[
        "Traxos, Scourge Eternal",
        "Afterthought Sentry",
        "Murmuring Volume",
    ]);
    let traxos = s.force_permanent_on_battlefield(0, "Traxos, Scourge Eternal");
    let tap = |s: &mut Scenario| {
        s.game_mut().state.permanents[traxos]
            .as_mut()
            .unwrap()
            .tapped = true;
    };
    tap(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(tapped(&s, traxos));

    s.set_player_mana_pool(0, "2");
    cast(&mut s, "Afterthought Sentry");
    // An artifact creature spell is one spell: one trigger.
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert!(!tapped(&s, traxos));

    tap(&mut s);
    s.set_player_mana_pool(0, "3");
    cast(&mut s, "Murmuring Volume");
    settle(&mut s);
    assert!(!tapped(&s, traxos));
}
