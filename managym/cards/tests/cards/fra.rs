use crate::{cast_prepared_insets, support::game::Scenario};
use managym::state::cost_modification::{CostModification, CostSubject};
use managym::state::permission::LeaveStack;

use managym::state::{ability::PaymentCost, predicate::CardPredicate};

// Release notes: fra/prepare #3, #5 (CR 723.3c, 704.5e)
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

#[test]
fn croaking_counterpart_prepares_unwind_history_without_copy_exceptions() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup},
        inspect::card_of,
        play::{cast, settle},
    };
    use managym::state::{
        card::CardType,
        effect::Modification,
        game_object::{ObjectKind, PlayerId, Target},
        mana::Color,
        player::ManaPayment,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Diviner of Victory", "Croaking Counterpart"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let original = enter_battlefield(&mut s, "Diviner of Victory");
    let first = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    s.set_player_mana_pool(0, "CGU");
    cast(&mut s, "Croaking Counterpart");
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);

    let frog = s
        .battlefield_permanents_named(0, "Diviner of Victory")
        .into_iter()
        .find(|&id| id != original)
        .expect("the Diviner token");
    assert_eq!(s.game().state[card_of(&s, frog)].kind(), ObjectKind::Token);
    let view = s.game().characteristics(frog);
    assert!(view.types.is_creature() && view.has_subtype("Frog"));
    assert_eq!(view.pt(), (1, 1));
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        [Color::Green]
    );
    assert!(s
        .game()
        .effects_on(frog)
        .any(|effect| effect.modification == Modification::Prepared));

    let copies = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0));
    assert_eq!(copies.len(), 2);
    let copy = copies.iter().copied().find(|&copy| copy != first).unwrap();
    let spell = &s.game().state[copy];
    assert_eq!(spell.kind(), ObjectKind::SpellCopy);
    assert_eq!(spell.name, "Unwind History");
    assert_eq!(spell.types.types, [CardType::Sorcery].into());
    assert!(!spell.has_subtype("Frog"));
    assert_eq!(
        spell.colors().into_iter().collect::<Vec<_>>(),
        [Color::Blue]
    );
    assert_eq!((spell.power, spell.toughness), (None, None));
}

#[test]
fn unwind_history_with_no_legal_target_does_not_surveil_or_reprepare() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup},
        inspect::{card_of, find_owned_card_off_battlefield, top_spell, zone_of},
        play::{bolt, cast_card, settle},
    };
    use managym::state::{
        effect::Modification, game_object::Target, player::ManaPayment, zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Diviner of Victory", "Gray Ogre", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let diviner = enter_battlefield(&mut s, "Diviner of Victory");
    let is_prepared = |s: &Scenario| {
        s.game()
            .effects_on(diviner)
            .any(|effect| effect.modification == Modification::Prepared)
    };
    assert!(is_prepared(&s));
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let unwind = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "CU");
    cast_card(&mut s, unwind);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(top_spell(&s).from_prepared);
    assert!(!is_prepared(&s));

    let mut control = s.clone();
    settle(&mut control);
    assert_eq!(zone_of(&control, ogre_card), Some(ZoneType::Hand));
    assert!(control.game().state.turn.history[0].surveilled);
    assert_eq!(control.game().characteristics(diviner).pt(), (2, 2));

    s.set_player_mana_pool(0, "R");
    bolt(&mut s, ogre);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert!(!s.game().state.turn.history[0].surveilled);
    assert_eq!(s.game().characteristics(diviner).pt(), (1, 1));
    assert!(!is_prepared(&s));
    s.assert_zone_size(0, ZoneType::Exile, 0);
}

#[test]
fn prepared_spells_accept_independent_alternative_costs() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup},
        inspect::{find_owned_card_off_battlefield, top_spell},
        play::{cast_card, castable, settle},
    };
    use managym::{
        flow::cast_permission::PlayGrant,
        state::{
            effect::Modification,
            game_object::PlayerId,
            mana::ManaCost,
            permission::{PlayCost, PlayDuration, PlayTerms},
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    let mut root = five_color_unfunded_setup(&["Konstrari Improviser"]);
    root.game_mut().mana_payment[0] = ManaPayment::Auto;
    let improviser = enter_battlefield(&mut root, "Konstrari Improviser");
    let tether = find_owned_card_off_battlefield(&root, 0, "Soul Tether");
    assert!(!castable(&mut root, tether));
    for (mana, cost, spent) in [
        ("CRR", PlayCost::Normal, 3),
        ("U", PlayCost::Mana(ManaCost::parse("{U}")), 1),
        ("", PlayCost::WithoutPayingManaCost, 0),
    ] {
        let mut s = root.clone();
        s.set_player_mana_pool(0, mana);
        if cost.is_alternative() {
            s.game_mut().state.cast_permissions.grant(PlayGrant::new(
                tether,
                PlayerId(0),
                PlayDuration::WhileInZone,
                PlayTerms {
                    cost,
                    ..Default::default()
                },
            ));
        }
        cast_card(&mut s, tether);
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), spent);
        assert_eq!(spell.cast_from, ZoneType::Exile);
        assert!(spell.from_prepared);
        assert!(!s
            .game()
            .effects_on(improviser)
            .any(|effect| effect.modification == Modification::Prepared));
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Heartwood Token").len(),
            1
        );
        s.assert_zone_size(0, ZoneType::Exile, 0);
    }
}

/// Heartwood Crafter's colorless mana pays Soul Tether cast from its
/// prepared exile copy but no spell from hand. Codie copies the prepared
/// spell; both viewers see two prepare spells, and the mana's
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
            .map(|object| (object.from_prepared, object.mana_spent))
            .collect();
        // Top first: Codie's copy above the prepared original.
        assert_eq!(prepared, [(true, 0), (true, 3)]);
        let input = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
        let rows: Vec<_> = input
            .rows("stack")
            .into_iter()
            .map(|row| (row[stack::FROM_PREPARED], row[stack::MANA_SPENT]))
            .collect();
        assert_eq!(rows, [(1.0, 0.0), (1.0, 3.0)]);
        let restored: Observation = serde_json::from_str(&obs.to_json()).unwrap();
        assert_eq!(restored.to_json(), obs.to_json());
    }
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        2
    );
}

/// Codie copies a prepare spell without triggering again. An ordinary cast
/// does not trigger it, and its activation prepares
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
    assert_eq!(prepared_spells(&s), [true, true]);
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

const PLANESWALKER_LANDS: [(&str, &str); 10] = [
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
];

#[test]
fn commons_and_annex_lands_check_their_controllers_planeswalkers_and_pay_either_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        inspect::tapped,
        play::{play_land, tapped_dual_land_pays_either_color},
    };
    use managym::state::permanent::CounterKind;

    for (name, colors) in PLANESWALKER_LANDS {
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
fn planeswalker_lands_do_not_count_a_simultaneous_planeswalker() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, pin_top},
        inspect::{counters_of, tapped},
        play::{cast_card, choose_mode, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{permanent::CounterKind, player::ManaPayment},
    };

    let ajani = "Ajani Resolute";
    for (land, _) in PLANESWALKER_LANDS {
        for top in [[ajani, land], [land, ajani]] {
            let mut s = five_color_unfunded_setup(&["Genesis Wave", ajani, land]);
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
            s.set_player_mana_pool(0, "2GGG");
            let cards = pin_top(&mut s, &top);
            let wave = move_to_hand(&mut s, "Genesis Wave");
            cast_card(&mut s, wave);
            choose_mode(&mut s, 2);
            pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            for card in cards {
                select_card(&mut s, card);
            }
            settle(&mut s);

            let [walker] = s.battlefield_permanents_named(0, ajani)[..] else {
                panic!("Genesis Wave puts Ajani onto the battlefield with {land}");
            };
            assert_eq!(counters_of(&s, walker, CounterKind::Loyalty), 2);
            let [land_id] = s.battlefield_permanents_named(0, land)[..] else {
                panic!("Genesis Wave puts {land} onto the battlefield with Ajani");
            };
            assert!(tapped(&s, land_id), "{land} revealed in order {top:?}");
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
fn theorist_draws_after_the_opponents_turn_based_draw() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::hand,
        play::resolve_top,
    };
    use managym::flow::turn::StepKind;

    let name = "The Theorist, Jace Beleren";
    let mut s = five_color_setup(&[name]);
    put_onto_battlefield(&mut s, 0, name);
    assert!(hand(&s, 0).is_empty());
    assert!(hand(&s, 1).is_empty());
    s.advance_to_active_step(1, StepKind::Draw);
    assert_eq!(hand(&s, 1).len(), 1);
    assert!(hand(&s, 0).is_empty());
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(hand(&s, 1).len(), 1);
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
            costs: vec![PaymentCost::Loyalty(LoyaltyCost::Fixed(0))],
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
                costs: [
                    Some(PaymentCost::Loyalty(LoyaltyCost::MinusX)),
                    (!take_target)
                        .then_some(PaymentCost::remove_counters(CounterKind::Loyalty, reserved)),
                ]
                .into_iter()
                .flatten()
                .collect(),
                effects: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                        effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                            TargetSpec::creature(),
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

// Release notes: fra/empower-jace #1 (CR 701.71a)
#[test]
fn no_admittance_creates_and_empowers_the_same_jace_token() {
    use crate::support::{
        game::response_priority_setup,
        inspect::counters_of,
        play::{cast, settle, target_opponent},
    };
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&["No Admittance", "Jace's Machinations"]);
    let mut machinations_first = s.clone();
    cast(&mut machinations_first, "Jace's Machinations");
    settle(&mut machinations_first);
    let [fresh_jace] = machinations_first.battlefield_permanents_named(0, "Jace Token")[..] else {
        panic!("Machinations creates one Jace token");
    };
    assert_eq!(
        counters_of(&machinations_first, fresh_jace, CounterKind::Loyalty),
        8
    );

    cast(&mut s, "No Admittance");
    target_opponent(&mut s);
    settle(&mut s);
    let [jace] = s.battlefield_permanents_named(0, "Jace Token")[..] else {
        panic!("one Jace token after the first empower");
    };
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);
    let view = s.game().characteristics(jace);
    assert!(view.types.is_planeswalker() && view.has_subtype("Jace"));
    assert_eq!(
        view.colors,
        [managym::state::mana::Color::Blue].into_iter().collect()
    );
    s.assert_life(1, 17);

    let mut repeated = s.clone();
    cast(&mut repeated, "No Admittance");
    target_opponent(&mut repeated);
    settle(&mut repeated);
    assert_eq!(
        repeated.battlefield_permanents_named(0, "Jace Token"),
        [jace]
    );
    assert_eq!(counters_of(&repeated, jace, CounterKind::Loyalty), 2);
    repeated.assert_life(1, 14);

    cast(&mut s, "Jace's Machinations");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Jace Token"), [jace]);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 9);
    s.assert_life(1, 17);
}

#[test]
fn empower_reuses_existing_tokens_and_chooses_only_one() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, counters_of},
        play::{cast, resolve_top, select_card, settle, target_opponent},
    };
    use managym::state::{
        card::{CardType, EntryScope, ReplacementEffect},
        permanent::CounterKind,
        predicate::CardPredicate,
    };

    let mut s = response_priority_setup(&["No Admittance", "Doubling Season", "Omniscience"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    for extra_entry_counter in [false, true] {
        let mut branch = s.clone();
        if extra_entry_counter {
            // Oath of Gideon's entry replacement, without its unrelated enters trigger.
            let oath = branch.force_permanent_on_battlefield(0, "Omniscience");
            let object = card_of(&branch, oath);
            branch.game_mut().state[object].replacement_effects =
                vec![ReplacementEffect::EntersWithCounters {
                    on: EntryScope::other_you_control(CardPredicate::card_type(
                        CardType::Planeswalker,
                    )),
                    kind: CounterKind::Loyalty,
                    count: 1.into(),
                    condition: None,
                }];
            branch.game_mut().state[object].statics.clear();
        }
        cast(&mut branch, "No Admittance");
        target_opponent(&mut branch);
        resolve_top(&mut branch);
        let tokens = branch.battlefield_permanents_named(0, "Jace Token");
        assert_eq!(tokens.len(), 2, "both tokens exist before the choice");
        let [chosen, other] = tokens[..] else {
            unreachable!()
        };
        let choice = card_of(&branch, chosen);
        select_card(&mut branch, choice);
        settle(&mut branch);
        if extra_entry_counter {
            assert_eq!(counters_of(&branch, chosen, CounterKind::Loyalty), 4);
            assert_eq!(counters_of(&branch, other, CounterKind::Loyalty), 2);
        } else {
            assert_eq!(
                branch.battlefield_permanents_named(0, "Jace Token"),
                [chosen]
            );
            assert_eq!(counters_of(&branch, chosen, CounterKind::Loyalty), 2);
        }

        cast(&mut branch, "No Admittance");
        target_opponent(&mut branch);
        resolve_top(&mut branch);
        if extra_entry_counter {
            assert_eq!(branch.battlefield_permanents_named(0, "Jace Token"), tokens);
            assert_eq!(branch.action_space().actions.len(), 2);
            let choice = card_of(&branch, other);
            select_card(&mut branch, choice);
            settle(&mut branch);
            assert_eq!(counters_of(&branch, chosen, CounterKind::Loyalty), 4);
            assert_eq!(counters_of(&branch, other, CounterKind::Loyalty), 4);
        } else {
            settle(&mut branch);
            assert_eq!(
                branch.battlefield_permanents_named(0, "Jace Token"),
                [chosen]
            );
            assert_eq!(counters_of(&branch, chosen, CounterKind::Loyalty), 4);
        }
    }
}

#[test]
fn empower_choices_survive_doubling_and_spend_loyalty() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, counters_of, hand, library_top, zone_of},
        play::{activate, cast_owned, pass_until, pay_rest, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{mana::Color, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Doubling Season", "Protege's Awakening"]);
    enter_battlefield(&mut s, "Doubling Season");
    enter_battlefield(&mut s, "Doubling Season");
    cast_owned(&mut s, "Protege's Awakening");
    pay_rest(&mut s);
    resolve_top(&mut s);
    while s.action_space().kind == ActionSpaceKind::Modal {
        s.step_action(0);
    }
    let candidates = s.battlefield_permanents_named(0, "Jace Token");
    assert_eq!(candidates.len(), 4);
    assert_eq!(s.action_space().actions.len(), 4);
    for id in candidates {
        let jace = s.game().characteristics(id);
        assert!(jace.types.is_planeswalker());
        assert_eq!(jace.subtypes, ["Jace"]);
        assert_eq!(jace.colors, [Color::Blue].into_iter().collect());
        assert_eq!(counters_of(&s, id, CounterKind::Loyalty), 0);

        let mut fork = s.clone();
        let object = card_of(&fork, id);
        select_card(&mut fork, object);
        settle(&mut fork);
        assert_eq!(fork.battlefield_permanents_named(0, "Jace Token"), [id]);
        assert_eq!(counters_of(&fork, id, CounterKind::Loyalty), 24);

        let mut surveil = fork.clone();
        let top = library_top(&surveil, 0);
        activate(&mut surveil, id, 0);
        pass_until(&mut surveil, ActionSpaceKind::LookAndSelect);
        assert_eq!(
            surveil.action_space().actions.len(),
            2,
            "one card or decline"
        );
        select_card(&mut surveil, top);
        settle(&mut surveil);
        assert_eq!(zone_of(&surveil, top), Some(ZoneType::Graveyard));
        assert_eq!(counters_of(&surveil, id, CounterKind::Loyalty), 23);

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
fn empower_ignores_nontoken_jace_but_accepts_a_token_copy() {
    use crate::support::{
        game::{put_onto_battlefield, response_priority_setup},
        inspect::counters_of,
        play::{cast, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };

    let name = "Jace, Reality Sculptor";
    let mut s = response_priority_setup(&[
        name,
        "Jace's Machinations",
        "Extravagant Replication",
        "Sakashima of a Thousand Faces",
    ]);
    let original = put_onto_battlefield(&mut s, 0, name);
    let starting_loyalty = counters_of(&s, original, CounterKind::Loyalty);

    let mut nontoken_only = s.clone();
    cast(&mut nontoken_only, "Jace's Machinations");
    resolve_top(&mut nontoken_only);
    assert_eq!(nontoken_only.action_space().kind, ActionSpaceKind::Priority);
    let [fresh] = nontoken_only.battlefield_permanents_named(0, "Jace Token")[..] else {
        panic!("a nontoken Jace doesn't stop empower from creating a token");
    };
    assert_eq!(counters_of(&nontoken_only, fresh, CounterKind::Loyalty), 8);
    assert_eq!(
        counters_of(&nontoken_only, original, CounterKind::Loyalty),
        starting_loyalty
    );

    // Sakashima keeps both same-name planeswalkers around for the comparison.
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    s.force_permanent_on_battlefield(0, "Extravagant Replication");
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);
    let jaces = s.battlefield_permanents_named(0, name);
    assert_eq!(jaces.len(), 2, "Replication makes one token copy");
    let copy = jaces.into_iter().find(|&id| id != original).unwrap();
    assert_eq!(
        counters_of(&s, copy, CounterKind::Loyalty),
        starting_loyalty
    );

    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Jace's Machinations");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.battlefield_permanents_named(0, "Jace Token").is_empty());
    assert_eq!(
        counters_of(&s, copy, CounterKind::Loyalty),
        starting_loyalty + 8
    );
    assert_eq!(
        counters_of(&s, original, CounterKind::Loyalty),
        starting_loyalty
    );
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
fn violent_echoes_counts_damage_already_marked_on_the_creature() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{card_of, counters_of, zone_of},
        play::{bolt, cast_owned, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_setup(&["Giant Spider", "Lightning Bolt", "Violent Echoes"]);
    let spider = put_onto_battlefield(&mut s, 1, "Giant Spider");
    let card = card_of(&s, spider);
    for marked in [false, true] {
        let mut branch = s.clone();
        if marked {
            bolt(&mut branch, spider);
            assert_eq!(zone_of(&branch, card), Some(ZoneType::Battlefield));
        }
        cast_owned(&mut branch, "Violent Echoes");
        assert!(branch.choose_target(Target::Permanent(spider)));
        settle(&mut branch);
        assert_eq!(zone_of(&branch, card), Some(ZoneType::Graveyard));
        let jace = branch.battlefield_permanents_named(0, "Jace Token")[0];
        assert_eq!(
            counters_of(&branch, jace, CounterKind::Loyalty),
            if marked { 5 } else { 2 }
        );
    }
}

// Release notes: fra/empower-jace #4 (CR 608.2b)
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
    pay_rest(&mut s);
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
fn plan_for_all_outcomes_counts_its_own_cast_and_triggers_above_the_next_turns_spell() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{card_of, counters_of, now, zone_of},
        play::{cast_card, cast_owned, resolve_top, select_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Plan for All Outcomes", "Sol Ring", "Counterspell"]);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.set_player_mana_pool(0, "4U");
    cast_owned(&mut s, "Plan for All Outcomes");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Plan for All Outcomes")
            .len(),
        1
    );
    assert!(s.battlefield_permanents_named(0, "Jace Token").is_empty());
    let same_turn = cast_owned(&mut s, "Sol Ring");
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, same_turn), Some(ZoneType::Battlefield));
    assert!(s.battlefield_permanents_named(0, "Jace Token").is_empty());

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "C");
    s.set_player_mana_pool(1, "UU");
    let ring = cast_owned(&mut s, "Sol Ring");
    assert!(s.battlefield_permanents_named(0, "Jace Token").is_empty());

    let assert_empowered = |branch: &Scenario| {
        let [jace] = branch.battlefield_permanents_named(0, "Jace Token")[..] else {
            panic!("Plan empowers exactly one Jace");
        };
        assert_eq!(counters_of(branch, jace, CounterKind::Loyalty), 1);
    };
    let mut ordinary = s.clone();
    resolve_top(&mut ordinary);
    let jace = ordinary.battlefield_permanents_named(0, "Jace Token")[0];
    let jace_card = card_of(&ordinary, jace);
    select_card(&mut ordinary, jace_card);
    assert_eq!(zone_of(&ordinary, ring), Some(ZoneType::Stack));
    assert_empowered(&ordinary);
    settle(&mut ordinary);
    assert_eq!(zone_of(&ordinary, ring), Some(ZoneType::Battlefield));

    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(now(&s, ring))));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ring), Some(ZoneType::Graveyard));
    assert!(s.battlefield_permanents_named(0, "Jace Token").is_empty());
    settle(&mut s);
    assert_empowered(&s);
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
fn rewrite_regrets_does_not_count_x_from_an_earlier_cast() {
    use crate::support::{
        inspect::{now, zone_of},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = auto_setup(&["Rewrite Regrets", "Fblthp, Knows the Way", "Lightning Bolt"]);
    let card = cast_fblthp_for_five(&mut s, 0);
    let [fblthp] = s.battlefield_permanents_named(0, "Fblthp, Knows the Way")[..] else {
        panic!("Fblthp should resolve");
    };
    s.set_player_mana_pool(0, "3BR");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(fblthp)));
    settle(&mut s);
    let dead = now(&s, card);
    assert_eq!(zone_of(&s, dead), Some(ZoneType::Graveyard));

    cast(&mut s, "Rewrite Regrets");
    assert!(s.choose_target(Target::GraveyardCard(dead)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Battlefield));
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
            assert_eq!(
                view.characteristics
                    .keywords
                    .has(managym::state::card::Keyword::Indestructible),
                index > 0
            );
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
fn ajanis_pridemate_and_ajani_each_trigger_on_the_same_life_gain() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        inspect::{card_of, counters_of},
        play::{activate, settle},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    let mut s = five_color_setup(&["Ajani Resolute", "Ajani's Pridemate"]);
    let ajani = enter_battlefield(&mut s, "Ajani Resolute");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 5);
    activate(&mut s, ajani, 1);
    settle(&mut s);
    let cat = s.battlefield_permanents_named(0, "Ajani's Pridemate")[0];
    let printed = s.force_permanent_on_battlefield(1, "Ajani's Pridemate");
    let state = &s.game().state;
    let token = &state[card_of(&s, cat)];
    assert!(token.mana_cost.is_none());
    assert_eq!(token.mana_value_with_x(0), 0);
    assert_eq!(state[card_of(&s, printed)].mana_value_with_x(0), 2);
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

#[test]
fn loyalty_grants_share_one_activation_per_planeswalker() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        play::{activate, settle},
    };
    use managym::{agent::action::Action, state::permanent::CounterKind};

    let jace = "The Theorist, Jace Beleren";
    let ajani = "Ajani Resolute";
    let grants = [
        "Avatar of Burgeoning Echoes",
        "Kiora of Salt and Sand",
        "Sanctum Lurker",
        "Way of the Cryomancer",
        "Way of the Deathbringer",
        "Way of the Healer",
        "Way of the Pyromancer",
        "Way of the Warlord",
        "Way of the Wildspeaker",
    ];
    let mut s = five_color_setup(&[&grants[..], &[jace, ajani]].concat());
    let jace = place_pw(&mut s, 0, jace);
    let ajani = place_pw(&mut s, 0, ajani);
    for grant in grants {
        s.force_permanent_on_battlefield(0, grant);
    }
    for walker in [jace, ajani] {
        set_counters(&mut s, walker, CounterKind::Loyalty, 24);
    }
    let offered = |s: &Scenario, walker| {
        s.action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ActivateAbility {
                    permanent,
                    ability_index,
                    ..
                } if *permanent == walker => Some(*ability_index),
                _ => None,
            })
            .collect::<Vec<_>>()
    };

    s.game_mut().scenario_refresh_priority().unwrap();
    let all = (0..3 + grants.len()).collect::<Vec<_>>();
    assert_eq!(offered(&s, jace), all);
    assert_eq!(offered(&s, ajani), all);
    for index in all.iter().copied() {
        let mut branch = s.clone();
        activate(&mut branch, jace, index);
        settle(&mut branch);
        assert!(offered(&branch, jace).is_empty(), "activated index {index}");
        assert_eq!(offered(&branch, ajani), all, "activated index {index}");
    }
}

#[test]
fn pyromancer_loyalty_uses_the_stack_and_can_be_countered() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::counters_of,
        play::{activate, cast_card, choose, choose_mode, offers_ability, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            game_object::PlayerId, permanent::CounterKind, player::ManaPayment,
            stack_object::StackObject,
        },
    };

    let jace = "The Theorist, Jace Beleren";
    let ajani = "Ajani Resolute";
    let way = "Way of the Pyromancer";
    let counter = "Sublime Epiphany";
    let mut s = five_color_unfunded_setup(&[jace, ajani, way, counter]);
    let jace = place_pw(&mut s, 0, jace);
    let ajani = place_pw(&mut s, 0, ajani);
    s.force_permanent_on_battlefield(0, way);
    let grant = printed_abilities(&s, jace);
    let other_grant = printed_abilities(&s, ajani);

    for (active, step) in [(0, StepKind::Upkeep), (1, StepKind::Main)] {
        let mut branch = s.clone();
        branch.advance_to_active_step(active, step);
        if active == 1 {
            branch.pass_priority();
        }
        assert_eq!(branch.action_space().player, Some(PlayerId(0)));
        assert!(!offers_ability(&mut branch, jace, grant));
    }

    assert!(offers_ability(&mut s, jace, grant));
    assert!(offers_ability(&mut s, ajani, other_grant));
    activate(&mut s, jace, grant);
    let [ability @ StackObject::ActivatedAbility(_)] = s.game().state.stack_objects.as_slice()
    else {
        panic!("the mana-producing loyalty ability uses the stack");
    };
    let target = ability.as_target();
    let mana = |s: &Scenario| s.game().state.players[0].mana_pool.total();
    assert_eq!(mana(&s), 0);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 4);
    assert!(!offers_ability(&mut s, ajani, other_grant));

    let mut resolved = s.clone();
    settle(&mut resolved);
    assert_eq!(mana(&resolved), 1);
    assert!(offers_ability(&mut resolved, ajani, other_grant));

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let counter = force_new_card_in_hand(&mut s, 1, counter);
    s.game_mut().mana_payment[1] = ManaPayment::Auto;
    s.set_player_mana_pool(1, "4UU");
    cast_card(&mut s, counter);
    choose_mode(&mut s, 1);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    }
    assert!(s.choose_target(target));
    settle(&mut s);
    assert_eq!(mana(&s), 0);
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 4);
    assert!(!offers_ability(&mut s, jace, grant));
    assert!(!offers_ability(&mut s, jace, 0));
    assert!(offers_ability(&mut s, ajani, other_grant));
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
/// and Avatar's counters per land.
#[test]
fn way_grants_resolve_through_their_holders() {
    use crate::support::{
        game::{five_color_setup, move_from_library, set_counters},
        inspect::{card_of, counters_of},
        play::{activate, choose, fork_choosing, fork_selecting, play_land, resolve_top, settle},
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

fn cryomancer_ready(extra: &[&str]) -> Scenario {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{activate, enter_and_settle, resolve_top},
    };
    use managym::state::player::ManaPayment;

    let way = "Way of the Cryomancer";
    let mut s = five_color_unfunded_setup(&[&[way], extra].concat());
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    enter_and_settle(&mut s, way);
    let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
    activate(&mut s, jace, 2);
    resolve_top(&mut s);
    s
}

#[test]
fn cryomancer_copy_keeps_x_and_division_with_none_some_or_all_targets_changed() {
    use crate::support::{
        inspect::top_spell,
        play::{cast, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        state::game_object::{PlayerId, Target},
    };

    let mut s = cryomancer_ready(&["Rolling Thunder", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let you = Target::Player(PlayerId(0));
    let opponent = Target::Player(PlayerId(1));
    let creature = Target::Permanent(giant);
    s.set_player_mana_pool(0, "3RR");
    cast(&mut s, "Rolling Thunder");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(opponent));
    assert!(s.choose_target(creature));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    choose_mode(&mut s, 2);
    resolve_top(&mut s);

    for (targets, life, damage) in [
        ([opponent, creature], (20, 18), 1),
        ([you, creature], (18, 20), 1),
        ([you, opponent], (18, 19), 0),
    ] {
        let mut branch = s.clone();
        for (old, new) in [opponent, creature].into_iter().zip(targets) {
            if old == new {
                assert!(branch.take_action_by_type(ActionType::DeclineChoice));
            } else {
                assert!(branch.choose_target(new));
            }
        }
        assert_eq!(branch.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(branch.game().state.stack_objects.len(), 2);
        let copy = top_spell(&branch);
        assert_eq!(copy.targets, targets);
        assert_eq!(copy.x, 3);
        assert_eq!(copy.target_divisions, [2, 1]);
        resolve_top(&mut branch);
        assert_eq!((branch.life(0), branch.life(1)), life);
        assert_eq!(
            branch.game().state.permanents[giant]
                .as_ref()
                .unwrap()
                .damage,
            damage
        );

        assert_eq!(top_spell(&branch).targets, [opponent, creature]);
        resolve_top(&mut branch);
        assert_eq!((branch.life(0), branch.life(1)), (life.0, life.1 - 2));
        assert_eq!(
            branch.game().state.permanents[giant]
                .as_ref()
                .unwrap()
                .damage,
            damage + 1
        );
    }
}

#[test]
fn cryomancer_copy_keeps_an_illegal_target_when_there_is_no_legal_replacement() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, top_spell, zone_of},
        play::{cast, cast_card, resolve_top},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = cryomancer_ready(&["Disenchant"]);
    let way = s.battlefield_permanents_named(0, "Way of the Cryomancer")[0];
    let way_card = card_of(&s, way);
    let target = Target::Permanent(way);
    let response = force_new_card_in_hand(&mut s, 1, "Disenchant");
    s.set_player_mana_pool(0, "1W");
    s.set_player_mana_pool(1, "1W");
    let original = cast(&mut s, "Disenchant");
    assert!(s.choose_target(target));
    s.pass_priority();
    cast_card(&mut s, response);
    assert!(s.choose_target(target));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, way_card), Some(ZoneType::Graveyard));

    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    assert_eq!(top_spell(&s).targets, [target]);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, original), Some(ZoneType::Graveyard));
}

#[test]
fn cryomancer_copy_keeps_the_announced_mode_when_retargeted() {
    use crate::support::{
        inspect::{keywords, top_spell},
        play::{cast, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::Keyword, game_object::Target},
    };

    let mut s = cryomancer_ready(&["Emerald Charm", "Serra Angel", "Shivan Dragon"]);
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    let dragon = s.force_permanent_on_battlefield(1, "Shivan Dragon");
    s.set_player_mana_pool(0, "G");
    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(angel)));
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(dragon)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(top_spell(&s).chosen_modes, [2]);
    resolve_top(&mut s);
    assert!(!keywords(&s, dragon).has(Keyword::Flying));
    assert!(keywords(&s, angel).has(Keyword::Flying));
    resolve_top(&mut s);
    assert!(!keywords(&s, angel).has(Keyword::Flying));
}

#[test]
fn cryomancer_copy_uses_the_original_kicker_without_paying_again() {
    use crate::support::{
        inspect::{card_of, top_spell, zone_of},
        play::{cast, choose, resolve_top},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = cryomancer_ready(&["Into the Roil", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let (ogre_card, giant_card) = (card_of(&s, ogre), card_of(&s, giant));
    s.set_player_mana_pool(0, "4UUUU");
    cast(&mut s, "Into the Roil");
    for kicked in [false, true] {
        let mut s = s.clone();
        choose(&mut s, |a| match a {
            Action::PayCost { .. } => kicked,
            Action::Decline { .. } => !kicked,
            _ => false,
        });
        assert!(s.choose_target(Target::Permanent(ogre)));
        let mana = if kicked { 4 } else { 6 };
        assert_eq!(s.game().state.players[0].mana_pool.total(), mana);
        resolve_top(&mut s);
        assert!(s.choose_target(Target::Permanent(giant)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(top_spell(&s).kicked, kicked);
        assert!(top_spell(&s).spent.is_empty());
        assert_eq!(s.game().state.players[0].mana_pool.total(), mana);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Hand));
        assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Battlefield));
        assert_eq!(s.zone_size(0, ZoneType::Hand), usize::from(kicked));
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
        assert_eq!(s.zone_size(0, ZoneType::Hand), 2 * usize::from(kicked));
    }
}

#[test]
fn cryomancer_copy_is_not_cast_and_makes_its_own_resolution_choice() {
    use crate::support::{
        game::pin_top,
        inspect::{hand, library, now},
        play::{cast, choose, pass_until},
    };
    use managym::agent::action::{Action, ActionSpaceKind};

    let mut s = cryomancer_ready(&["Opt", "Winter, Team Player"]);
    let winter = s.force_permanent_on_battlefield(0, "Winter, Team Player");
    let [first, second, third]: [_; 3] = pin_top(&mut s, &["Plains", "Island", "Swamp"])
        .try_into()
        .unwrap();
    let power = s.game().characteristics(winter).power;
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Opt");
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    pass_until(&mut s, ActionSpaceKind::Scry);
    assert_eq!(s.game().characteristics(winter).power, power + 1);
    assert!(hand(&s, 0).is_empty());

    choose(&mut s, |a| {
        matches!(
            a,
            Action::ScryCard {
                to_bottom: true,
                ..
            }
        )
    });
    assert_eq!(hand(&s, 0), [now(&s, second)]);
    assert_eq!(library(&s, 0)[0], first);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    pass_until(&mut s, ActionSpaceKind::Scry);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ScryCard {
                to_bottom: false,
                ..
            }
        )
    });
    assert_eq!(hand(&s, 0), [now(&s, second), now(&s, third)]);
    assert_eq!(s.game().characteristics(winter).power, power + 1);
    assert!(s.game().state.stack_objects.is_empty());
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

#[test]
fn sanctum_lurker_protects_only_its_controllers_planeswalkers() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, counters_of, zone_of},
        play::{activate, cast, offers_ability, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    let theorist = "The Theorist, Jace Beleren";
    let mut s = response_priority_setup(&[
        "Sanctum Lurker",
        "Lightning Bolt",
        "Ajani Resolute",
        theorist,
    ]);
    let lurker_card = cast(&mut s, "Sanctum Lurker");
    settle(&mut s);
    let lurker = s.battlefield_permanents_named(0, "Sanctum Lurker")[0];
    let [token] = s.battlefield_permanents_named(0, "Jace Token")[..] else {
        panic!("Lurker's enters trigger creates a Jace token");
    };
    assert_eq!(counters_of(&s, token, CounterKind::Loyalty), 1);

    let own = place_pw(&mut s, 0, theorist);
    let other = place_pw(&mut s, 1, theorist);
    let own_card = card_of(&s, own);
    let other_card = card_of(&s, other);
    for walker in [own, other] {
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Permanent(walker)));
        settle(&mut s);
    }
    assert_eq!(zone_of(&s, own_card), Some(ZoneType::Battlefield));
    assert_eq!(counters_of(&s, own, CounterKind::Loyalty), 0);
    assert_eq!(zone_of(&s, other_card), Some(ZoneType::Graveyard));
    assert!(offers_ability(&mut s, own, 0));
    assert!(!offers_ability(&mut s, own, 1));
    assert!(offers_ability(&mut s, own, 3));

    let mut zero = s.clone();
    let ajani = place_pw(&mut zero, 0, "Ajani Resolute");
    cast(&mut zero, "Lightning Bolt");
    assert!(zero.choose_target(Target::Permanent(ajani)));
    settle(&mut zero);
    assert_eq!(counters_of(&zero, ajani, CounterKind::Loyalty), 0);
    activate(&mut zero, ajani, 0);
    settle(&mut zero);
    zero.assert_life(0, 21);
    assert_eq!(counters_of(&zero, ajani, CounterKind::Loyalty), 1);

    for (mut branch, before) in [(s.clone(), 0), (s.clone(), 3)] {
        crate::support::game::set_counters(&mut branch, own, CounterKind::Loyalty, before);
        activate(&mut branch, own, 3);
        settle(&mut branch);
        assert_eq!(counters_of(&branch, own, CounterKind::Loyalty), before + 2);
        branch.assert_life(0, 21);
        branch.assert_life(1, 19);
    }

    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(lurker)));
    settle(&mut s);
    assert_eq!(zone_of(&s, lurker_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, own_card), Some(ZoneType::Graveyard));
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
        state::{
            game_object::PlayerId, permanent::CounterKind, stack_object::StackObject,
            zone::ZoneType,
        },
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
    assert_eq!(hand(&s, 0).len(), cards);
    s.advance_until(
        |s| hand(s, 0).len() > cards || s.game().state.stack_objects.is_empty(),
        "Mind Sculptor should draw while the loyalty ability is on the stack".into(),
    );
    assert_eq!(hand(&s, 0).len(), cards + 1);
    assert!(s
        .game()
        .state
        .stack_objects
        .iter()
        .any(|ability| matches!(ability, StackObject::ActivatedAbility(_))));
    assert!(s.battlefield_permanents_named(0, "Beast Token").is_empty());
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Beast Token").len(), 1);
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
        play::{activate, resolve_top, settle},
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
    assert!(s.battlefield_permanents_named(0, "Cadet").is_empty());
    resolve_top(&mut s);
    let cadets = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(cadets.len(), 1);
    assert_eq!(s.game().characteristics(cadets[0]).pt(), (2, 2));
    assert!(!keywords(&s, cadets[0]).has(Keyword::Haste));
    settle(&mut s);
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

fn cast_fblthp_for_five(s: &mut Scenario, seat: usize) -> managym::state::game_object::ObjectId {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::top_spell,
        play::{cast_card, choose_mode, settle},
    };

    let card = force_new_card_in_hand(s, seat, "Fblthp, Knows the Way");
    s.set_player_mana_pool(seat, "5GG");
    cast_card(s, card);
    choose_mode(s, 5);
    let spell = top_spell(s);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 7);
    settle(s);
    card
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

    // 3. Ajani becomes a creature after targeting and gets both counters.
    let teyo_old = s.battlefield_permanents_named(0, "Teyo, Lightshield Expert")[0];
    let teyo_old_obj = s.game().permanent_object(teyo_old).unwrap();
    s.game_mut().move_object(teyo_old_obj, ZoneType::Graveyard);
    let teyo3 = force_new_card_in_hand(&mut s, 0, "Teyo, Lightshield Expert");
    cast_card(&mut s, teyo3);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ajani)));
    until_end_of_turn(&mut s, ajani, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        ajani,
        Modification::SetBasePt {
            power: Some(3),
            toughness: Some(3),
        },
    );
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
        play::{cast_card, choose_mode, select_card, settle},
    };
    use managym::state::{player::ManaPayment, target::Target};

    // Path 1: sacrifice a planeswalker + pay {1}{B}; {4}{B} is unaffordable,
    // so the sacrifice is the only way announced.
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

    // Path 2: announce paying {3} instead of sacrificing (CR 601.2b).
    let opp_pw2 = place_pw(&mut s, 1, "Vivien Reid");
    let own_pw2 = place_pw(&mut s, 0, "Ajani Resolute");
    s.set_player_mana_pool(0, "4B");
    let spell2 = force_new_card_in_hand(&mut s, 0, "Silence the Echo");
    cast_card(&mut s, spell2);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(opp_pw2)));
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
fn break_under_pressure_finds_the_current_maximum_even_with_hexproof() {
    use crate::support::{
        game::{force_new_card_in_hand, until_end_of_turn},
        inspect::{keywords, offered_targets},
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::PlayerId,
        target::Target,
    };

    let mut s = auto_setup(&[
        "Break Under Pressure",
        "Unsummon",
        "Shivan Dragon",
        "Vivien Reid",
        "Hill Giant",
    ]);
    let dragon = s.force_permanent_on_battlefield(1, "Shivan Dragon");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let vivien = place_pw(&mut s, 1, "Vivien Reid");
    until_end_of_turn(
        &mut s,
        vivien,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    assert!(keywords(&s, vivien).has(Keyword::Hexproof));

    let spell = force_new_card_in_hand(&mut s, 0, "Break Under Pressure");
    let bounce = force_new_card_in_hand(&mut s, 1, "Unsummon");
    cast_card(&mut s, spell);
    let opponent = Target::Player(PlayerId(1));
    assert_eq!(offered_targets(&s), [opponent]);
    assert!(s.choose_target(opponent));

    let mut no_response = s.clone();
    settle(&mut no_response);
    assert!(no_response.game().state.permanents[dragon].is_none());
    assert!(no_response.game().state.permanents[vivien].is_some());
    assert!(no_response.game().state.permanents[giant].is_some());

    if s.action_space().player == Some(PlayerId(0)) {
        s.pass_priority();
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, bounce);
    assert!(s.choose_target(Target::Permanent(dragon)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[dragon].is_none());
    assert!(s.game().state.permanents[vivien].is_some());
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.assert_life(0, 20);

    settle(&mut s);
    assert!(s.game().state.permanents[vivien].is_none());
    assert!(s.game().state.permanents[giant].is_some());
    s.assert_life(0, 22);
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
        game::{force_new_card_in_hand, move_card, set_counters},
        inspect::{card_of, counters_of, has_action},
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
    assert!(
        !has_action(&s, |a| matches!(a, Action::ChooseMode { mode: 2, .. })),
        "picking the last bullet first cannot complete a pair"
    );
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert!(
        !has_action(&s, |a| matches!(a, Action::Decline { .. })),
        "cannot decline with only one mode chosen"
    );
    let target_card = card_of(&s, opp_pw);
    for second_mode in [1, 2] {
        let mut legal = s.clone();
        choose(
            &mut legal,
            |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == second_mode),
        );
        assert!(legal.choose_target(Target::Permanent(opp_pw)));
        let mut illegal = legal.clone();
        move_card(&mut illegal, target_card, ZoneType::Graveyard);
        settle(&mut illegal);
        assert!(illegal.battlefield_permanents_named(0, "Cadet").is_empty());
        assert_eq!(
            illegal.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
            hand_before
        );

        settle(&mut legal);
        assert_eq!(counters_of(&legal, opp_pw, CounterKind::Loyalty), 1);
        assert_eq!(
            legal.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
            hand_before + usize::from(second_mode == 2)
        );
        assert_eq!(
            legal.battlefield_permanents_named(0, "Cadet").len(),
            usize::from(second_mode == 1)
        );
    }
}

#[test]
fn compel_brutality_creature_and_planeswalker_modes() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card, set_counters, until_end_of_turn},
        inspect::{card_of, counters_of, permanent},
        play::{cast_card, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{effect::Modification, permanent::CounterKind, target::Target, zone::ZoneType},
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

    let mut weakened = s.clone();
    until_end_of_turn(&mut weakened, own_deathtouch, Modification::pump(-1, 0));
    settle(&mut weakened);
    assert_eq!(permanent(&weakened, opp_giant).damage, 0);

    let mut departed = s.clone();
    let mabel_card = card_of(&departed, own_deathtouch);
    move_card(&mut departed, mabel_card, ZoneType::Graveyard);
    settle(&mut departed);
    assert_eq!(permanent(&departed, opp_giant).damage, 0);

    settle(&mut s);
    assert!(
        s.game().state.permanents[opp_giant].is_none(),
        "source attribution preserves deathtouch on creature bite"
    );

    // Mode 1: the source's loyalty at resolution determines the damage.
    let own_pw = place_pw(&mut s, 0, "Vivien Reid");
    set_counters(&mut s, own_pw, CounterKind::Loyalty, 4);
    let opp_pw = place_pw(&mut s, 1, "Vivien Reid");
    set_counters(&mut s, opp_pw, CounterKind::Loyalty, 5);
    let spell2 = force_new_card_in_hand(&mut s, 0, "Compel Brutality");
    cast_card(&mut s, spell2);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert!(s.choose_target(Target::Permanent(own_pw)));
    assert!(s.choose_target(Target::Permanent(opp_pw)));

    let mut departed = s.clone();
    let vivien_card = card_of(&departed, own_pw);
    move_card(&mut departed, vivien_card, ZoneType::Graveyard);
    settle(&mut departed);
    assert_eq!(counters_of(&departed, opp_pw, CounterKind::Loyalty), 5);

    set_counters(&mut s, own_pw, CounterKind::Loyalty, 2);
    settle(&mut s);
    assert_eq!(counters_of(&s, opp_pw, CounterKind::Loyalty), 3);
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
fn identity_echo_puts_only_the_first_hit_onto_the_battlefield() {
    use crate::support::{
        game::{pin_top, response_priority_setup},
        inspect::{card_of, library, now, zone_of},
        play::{activate, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = response_priority_setup(&[
        "Identity Echo",
        "Juggernaut",
        "Lightning Bolt",
        "Serra Angel",
        "Hill Giant",
    ]);
    let echo = s.force_permanent_on_battlefield(0, "Identity Echo");
    let creature = s.force_permanent_on_battlefield(0, "Juggernaut");
    let untouched = s.force_permanent_on_battlefield(0, "Hill Giant");
    let creature_card = card_of(&s, creature);
    let [bolt, angel, giant] =
        pin_top(&mut s, &["Lightning Bolt", "Serra Angel", "Hill Giant"])[..]
    else {
        unreachable!()
    };

    activate(&mut s, echo, 0);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(&mut s);
    assert_eq!(zone_of(&s, creature_card), Some(ZoneType::Exile));
    assert!(s.game().state.permanents[untouched].is_some());
    assert_eq!(zone_of(&s, angel), Some(ZoneType::Battlefield));
    let library = library(&s, 0);
    assert_eq!(library.first(), Some(&now(&s, bolt)));
    assert_eq!(library.last(), Some(&now(&s, giant)));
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
fn face_yourself_copies_token_and_clone_values_without_battlefield_changes() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::{counters, keywords, permanent, permanent_of, tapped},
        play::{cast, cast_clone_as, pass_until, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::{CardType, Keyword},
            effect::Modification,
            game_object::{PlayerId, Target},
            mana::Color,
            permanent::CounterKind,
        },
    };

    let mut s = auto_setup(&[
        "Face Yourself",
        "Croaking Counterpart",
        "Clone",
        "Gray Ogre",
        "Rune-Sealed Wall",
        "Embercleave",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wall = s.force_permanent_on_battlefield(1, "Rune-Sealed Wall");
    cast(&mut s, "Croaking Counterpart");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let frog = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    let clone = cast_clone_as(&mut s, wall);
    let clone = permanent_of(&s, clone).unwrap();

    cast(&mut s, "Embercleave");
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(clone)));
    settle(&mut s);
    s.game_mut().state.permanents[clone].as_mut().unwrap().tap();
    set_counters(&mut s, clone, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(&mut s, clone, Modification::AddTypes(vec![CardType::Land]));
    until_end_of_turn(&mut s, frog, Modification::SetColors([Color::Red].into()));
    assert!(keywords(&s, clone).has(Keyword::DoubleStrike));

    cast(&mut s, "Face Yourself");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let copies = |name, source| {
        let [copy] = s
            .battlefield_permanents_named(0, name)
            .into_iter()
            .filter(|&id| id != source)
            .collect::<Vec<_>>()[..]
        else {
            panic!("expected one new {name} token");
        };
        copy
    };
    let view = s.game().characteristics(copies("Gray Ogre", frog));
    assert!(view.has_subtype("Frog"));
    assert_eq!(view.pt(), (1, 1));
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        [Color::Green]
    );

    let copy = copies("Rune-Sealed Wall", clone);
    let view = s.game().characteristics(copy);
    assert_eq!(view.pt(), s.game().characteristics(wall).pt());
    assert!(view.keywords.has(Keyword::Defender) && view.keywords.has(Keyword::Haste));
    assert!(!view.keywords.has(Keyword::DoubleStrike) && !view.is_land());
    assert_eq!(counters(&s, copy), 0);
    assert!(!tapped(&s, copy));
    let cleave = s.battlefield_permanents_named(0, "Embercleave")[0];
    assert_eq!(
        permanent(&s, cleave).attached_object(),
        s.game().permanent_object(clone)
    );
}

#[test]
fn face_yourself_resolves_entry_choices_and_creates_all_copies_together() {
    use crate::support::{
        game::set_counters,
        inspect::{counters, hand},
        play::{cast, choose_entry_value, resolve_top, settle},
    };
    use managym::state::{game_object::PlayerId, permanent::CounterKind, target::Target};

    let mut s = auto_setup(&[
        "Face Yourself",
        "Good-Fortune Unicorn",
        "Wall of Omens",
        "Graft Surgeon",
        "Adaptive Automaton",
    ]);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Good-Fortune Unicorn");
    }
    s.force_permanent_on_battlefield(1, "Wall of Omens");
    s.force_permanent_on_battlefield(1, "Adaptive Automaton");
    let surgeon = s.force_permanent_on_battlefield(1, "Graft Surgeon");
    set_counters(&mut s, surgeon, CounterKind::PlusOnePlusOne, 5);

    cast(&mut s, "Face Yourself");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let hand_before = hand(&s, 0).len();
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Frog");
    let [surgeon] = s.battlefield_permanents_named(0, "Graft Surgeon")[..] else {
        panic!("one surgeon copy");
    };
    assert_eq!(counters(&s, surgeon), 1, "the copy's own entry counter");
    settle(&mut s);
    assert_eq!(
        hand(&s, 0).len(),
        hand_before + 1,
        "the Wall's entry trigger"
    );
    let [first, second] = s.battlefield_permanents_named(0, "Good-Fortune Unicorn")[..] else {
        panic!("two Unicorn copies");
    };
    for unicorn in [first, second] {
        assert_eq!(
            counters(&s, unicorn),
            1,
            "each Unicorn sees the other enter"
        );
    }
    assert_eq!(counters(&s, surgeon), 3, "both Unicorns see the surgeon");
    let automaton = s.battlefield_permanents_named(0, "Adaptive Automaton")[0];
    assert!(s.game().characteristics(automaton).has_subtype("Frog"));
}

#[test]
fn face_yourself_copies_an_x_creature_with_x_zero() {
    use crate::support::{
        inspect::{counters, permanent_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{game_object::PlayerId, target::Target};

    let mut s = auto_setup(&["Face Yourself", "Wildwood Scourge", "Wilt-Leaf Liege"]);
    s.force_permanent_on_battlefield(0, "Wilt-Leaf Liege");
    let original = cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 3);
    settle(&mut s);
    let original = permanent_of(&s, original).unwrap();
    assert_eq!(counters(&s, original), 3);

    cast(&mut s, "Face Yourself");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let copies = s.battlefield_permanents_named(0, "Wildwood Scourge");
    assert_eq!(copies.len(), 2);
    let copy = copies.into_iter().find(|&id| id != original).unwrap();
    assert_eq!(counters(&s, copy), 0);
    assert_eq!(s.game().characteristics(copy).pt(), (2, 2));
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
            ability::{Condition, Effect, ObjectSelector, TriggerRuleBody},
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

    let effects = vec![Effect::sacrifice_this()];
    let pack = default_content_pack();
    let resolving = rules_tokens(&effects, pack).unwrap();
    let announced = rules_tokens(
        &TriggerRuleBody {
            intervening_if: Some(Condition::not(Condition::at_least(
                ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Planeswalker))
                    .count(),
                1,
            ))),
            program: effects.into(),
        },
        pack,
    )
    .unwrap();
    let assert_program = |s: &crate::support::game::Scenario, kind, count, expected: &[_]| {
        let obs = Observation::for_player(s.game(), PlayerId(0));
        let frames: Vec<_> = obs.continuation.iter().filter(|f| f.kind == kind).collect();
        assert_eq!(frames.len(), count, "continuation kind {kind}");
        for frame in frames {
            assert_eq!(frame.program, expected, "continuation kind {kind}");
        }
    };

    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_program(&s, 7, 2, &announced); // Waiting triggers.

    s.step_action(0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_program(&s, 3, 2, &announced); // Stacked triggers.

    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_program(&s, 5, 1, &resolving); // Suspended resolution.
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
fn machinations_grants_only_jaces_loyalty_timing_until_end_of_turn() {
    use crate::support::{
        game::{force_new_card_in_hand, response_priority_setup},
        inspect::{counters_of, zone_of},
        play::{activate, cast_card, offers_ability, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };

    let jace_name = "The Theorist, Jace Beleren";
    let mut s = response_priority_setup(&["Jace's Machinations", jace_name, "Ajani Resolute"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Jace's Machinations");
    let jace = place_pw(&mut s, 0, jace_name);
    let ajani = place_pw(&mut s, 0, "Ajani Resolute");
    let ajani_loyalty = counters_of(&s, ajani, CounterKind::Loyalty);

    s.advance_to_active_step(1, StepKind::Upkeep);
    s.set_player_mana_pool(0, "2U");
    s.pass_priority();
    assert!(!offers_ability(&mut s, jace, 0));
    cast_card(&mut s, spell);
    settle(&mut s);
    s.pass_priority();
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    let [token] = s.battlefield_permanents_named(0, "Jace Token")[..] else {
        panic!("one empowered token alongside the nontoken Jace");
    };
    assert_eq!(counters_of(&s, token, CounterKind::Loyalty), 8);
    assert!(offers_ability(&mut s, jace, 0));
    assert!(offers_ability(&mut s, token, 1));
    assert!(!offers_ability(&mut s, ajani, 0));
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), ajani_loyalty);
    s.assert_life(0, 20);

    let mut activated = s.clone();
    activate(&mut activated, jace, 0);
    settle(&mut activated);
    assert_eq!(counters_of(&activated, jace, CounterKind::Loyalty), 4);
    assert_eq!(
        activated
            .battlefield_permanents_named(0, "Illusion Token")
            .len(),
        1
    );

    s.advance_to_active_step(0, StepKind::Upkeep);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert!(!offers_ability(&mut s, jace, 0));
    assert!(!offers_ability(&mut s, token, 1));
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 3);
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
fn countersculpt_announces_payable_additional_costs() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{counters_of, now, top_spell, zone_of},
        play::{cast_card, choose_mode, select_card, settle, spend_colorless},
    };
    use managym::state::{
        game_object::Target, permanent::CounterKind, player::ManaPayment, zone::ZoneType,
    };

    for (jace_in_play, jace_in_hand, mana, choose_mana) in [
        (true, false, "UU", false),
        (false, true, "1UU", false),
        (false, true, "1UU", true),
        (false, false, "1UU", true),
    ] {
        let mut s = five_color_unfunded_setup(&[
            "Countersculpt",
            "Gray Ogre",
            "The Theorist, Jace Beleren",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "2R");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast_card(&mut s, ogre);
        let spell = now(&s, ogre);
        let countersculpt = force_new_card_in_hand(&mut s, 0, "Countersculpt");
        let jace =
            jace_in_hand.then(|| force_new_card_in_hand(&mut s, 0, "The Theorist, Jace Beleren"));
        let beheld = if jace_in_play {
            s.game_mut()
                .create_token("token.jace", managym::state::game_object::PlayerId(0))
                .unwrap();
            let jace = s.battlefield_permanents_named(0, "Jace Token")[0];
            crate::support::game::set_counters(&mut s, jace, CounterKind::Loyalty, 1);
            Some(s.game().state.permanents[jace].as_ref().unwrap().object)
        } else {
            jace
        };
        s.set_player_mana_pool(0, mana);
        cast_card(&mut s, countersculpt);
        if jace_in_hand {
            choose_mode(&mut s, usize::from(choose_mana));
        }
        assert!(s.choose_target(Target::StackSpell(spell)));
        if !choose_mana {
            select_card(&mut s, beheld.unwrap());
        }
        spend_colorless(&mut s);
        assert_eq!(top_spell(&s).spent.total(), if choose_mana { 3 } else { 2 });
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        let token = s.battlefield_permanents_named(0, "Jace Token")[0];
        assert_eq!(
            counters_of(&s, token, CounterKind::Loyalty),
            if jace_in_play { 2 } else { 1 }
        );
    }
}

#[test]
fn countersculpts_beheld_hand_card_stays_revealed_while_the_spell_is_on_the_stack() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::now,
        play::{cast_card, select_card, settle, spend_colorless},
    };
    use managym::{
        agent::observation::Observation,
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
        state::{
            game_object::{PlayerId, Target},
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    let mut s =
        five_color_unfunded_setup(&["Countersculpt", "Gray Ogre", "The Theorist, Jace Beleren"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2R");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    let spell = now(&s, ogre);
    let countersculpt = force_new_card_in_hand(&mut s, 0, "Countersculpt");
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let forest_id = s.game().state[forest].id.0 as i32;
    let jace = force_new_card_in_hand(&mut s, 0, "The Theorist, Jace Beleren");
    let jace_definition = s.game().state[jace].definition_id;
    let jace_id = s.game().state[jace].id.0 as i32;
    s.set_player_mana_pool(0, "UU");
    // Only beholding is affordable, so the cost branch is forced.
    cast_card(&mut s, countersculpt);
    assert!(s.choose_target(Target::StackSpell(spell)));
    select_card(&mut s, jace);
    spend_colorless(&mut s);

    let hand_ids = |game: &managym::Game, viewer: PlayerId| {
        let obs = Observation::for_player(game, viewer);
        let cards = if viewer == PlayerId(0) {
            obs.agent_cards
        } else {
            obs.opponent_cards
        };
        cards
            .into_iter()
            .filter(|card| card.zone == ZoneType::Hand)
            .map(|card| card.id)
            .collect::<Vec<_>>()
    };
    // Public reveals precede the caster's other hand rows and appear exactly once.
    assert_eq!(hand_ids(s.game(), PlayerId(0)), [jace_id, forest_id]);
    assert_eq!(hand_ids(s.game(), PlayerId(1)), [jace_id]);
    // The library still holds other copies of Jace: both samplers keep the
    // revealed object in hand and count it toward the remembered Jace.
    let space = PossibleWorldSpace::for_viewer(s.game(), PlayerId(1));
    let materialized = space
        .materialize_index(s.game(), 0, 7, MaterializeMode::RefreshOpponentCommitment)
        .unwrap();
    let mut sampled = s.game().clone();
    sampled.determinize(PlayerId(1), 3).unwrap();
    for world in [sampled, materialized] {
        assert!(world
            .state
            .zones
            .contains(jace, ZoneType::Hand, PlayerId(0)));
        assert_eq!(world.state[jace].definition_id, jace_definition);
        assert_eq!(hand_ids(&world, PlayerId(1)), [jace_id]);
    }

    settle(&mut s);
    assert_eq!(hand_ids(s.game(), PlayerId(0)), [forest_id, jace_id]);
    assert!(hand_ids(s.game(), PlayerId(1)).is_empty());
    assert_eq!(
        Observation::for_player(s.game(), PlayerId(1))
            .opponent
            .known_hand
            .get(&jace_definition.0),
        Some(&1)
    );
}

#[test]
fn theorists_sanctum_behold_is_private_until_the_selected_card_is_revealed() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{now, tapped},
        play::{activate_first, choose, settle},
    };
    use managym::{
        agent::{
            action::Action, observation::Observation,
            observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
        },
        decision::Command,
        state::{game_object::PlayerId, permanent::CounterKind, player::ManaPayment},
    };
    for reveal in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Theorist's Sanctum",
            "The Theorist, Jace Beleren",
            "Gray Ogre",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let land = force_new_card_in_hand(&mut s, 0, "Theorist's Sanctum");
        let jace = force_new_card_in_hand(&mut s, 0, "The Theorist, Jace Beleren");
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let jace_definition = s.game().state[jace].definition_id.0;
        let other =
            |s: &crate::support::game::Scenario| Observation::for_player(s.game(), PlayerId(1));
        assert!(other(&s).opponent.known_hand.is_empty());
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |action| matches!(action, Action::PlayLand { object, .. } if *object == land),
        );
        let before = other(&s);
        assert!(before.opponent.known_hand.is_empty());
        assert!(before.action_space.actions.is_empty());
        InputRows::read(&before, &ObservationEncoderConfig::default()).unwrap();
        let frame = s.game().semantic_decision_frame().unwrap();
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|action| {
                if reveal {
                    matches!(action, Action::SelectCard { object, .. } if *object == jace)
                } else {
                    matches!(action, Action::Decline { .. })
                }
            })
            .unwrap();
        let offer_id = frame.offers[index].id.0;
        let command = Command {
            command_id: "sanctum-behold".into(),
            expected_revision: frame.revision,
            offer_id,
            object_preconditions: frame
                .object_candidates
                .into_iter()
                .filter(|candidate| candidate.offer_id == offer_id)
                .collect(),
        };
        let mut fork = s.game().clone();
        s.game_mut().execute_semantic_command(&command).unwrap();
        assert!(Observation::for_player(&fork, PlayerId(1))
            .opponent
            .known_hand
            .is_empty());
        fork.execute_semantic_command(&command).unwrap();
        assert_eq!(
            s.game().state.deterministic_hash(),
            fork.state.deterministic_hash()
        );
        let land = s.game().state.permanent_of(now(&s, land)).unwrap();
        assert_eq!(tapped(&s, land), !reveal);
        let known = other(&s).opponent.known_hand;
        if reveal {
            assert_eq!(known, [(jace_definition, 1)].into());
            s.set_player_mana_pool(0, "2U");
            activate_first(&mut s, land);
            settle(&mut s);
            let token = s.battlefield_permanents_named(0, "Jace Token")[0];
            assert_eq!(
                crate::support::inspect::counters_of(&s, token, CounterKind::Loyalty),
                2
            );
        } else {
            assert!(known.is_empty());
        }
    }
}

#[test]
fn guiding_hydra_may_pay_one_counter_at_combat() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::counters_of,
        play::{cast_card, choose, choose_mode, settle},
    };
    use managym::{
        agent::action::Action,
        state::{permanent::CounterKind, player::ManaPayment},
    };
    for pay in [false, true] {
        let mut s = five_color_unfunded_setup(&["Guiding Hydra", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = force_new_card_in_hand(&mut s, 0, "Guiding Hydra");
        s.set_player_mana_pool(0, "2W");
        cast_card(&mut s, card);
        choose_mode(&mut s, 2);
        settle(&mut s);
        let hydra = s.battlefield_permanents_named(0, "Guiding Hydra")[0];
        let kind = CounterKind::PlusOnePlusOne;
        assert_eq!(counters_of(&s, hydra, kind), 2);
        s.advance_until(
            |s| {
                s.action_space()
                    .actions
                    .iter()
                    .any(|action| matches!(action, Action::SelectCard { .. }))
            },
            "Hydra combat payment".into(),
        );
        choose(&mut s, |action| {
            if pay {
                matches!(action, Action::SelectCard { .. })
            } else {
                matches!(action, Action::Decline { .. })
            }
        });
        assert_eq!(counters_of(&s, hydra, kind), 2 - i32::from(pay));
        assert_eq!(counters_of(&s, ogre, kind), i32::from(pay));
    }
}

#[test]
fn gallia_exiles_another_graveyard_creature_for_its_return() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card, plant_in_graveyard},
        inspect::{can_activate_card, counters_of, offered_cards, tapped, zone_of},
        play::{activate_card, select_card, settle},
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType};
    for moved in [false, true] {
        let mut s = five_color_unfunded_setup(&["Gallia, Tragic Host", "Gray Ogre", "Island"]);
        let gallia = plant_in_graveyard(&mut s, 0, "Gallia, Tragic Host");
        let land = plant_in_graveyard(&mut s, 0, "Island");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "4B");
        assert!(!can_activate_card(&mut s, gallia));
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        activate_card(&mut s, gallia, 0);
        assert!(offered_cards(&s).contains(&ogre));
        assert!(!offered_cards(&s).contains(&gallia));
        assert!(!offered_cards(&s).contains(&land));
        select_card(&mut s, ogre);
        if moved {
            move_card(&mut s, gallia, ZoneType::Exile);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
        if moved {
            assert_eq!(zone_of(&s, gallia), Some(ZoneType::Exile));
        } else {
            let gallia = s.battlefield_permanents_named(0, "Gallia, Tragic Host")[0];
            assert!(tapped(&s, gallia));
            assert_eq!(counters_of(&s, gallia, CounterKind::PlusOnePlusOne), 1);
        }
    }
}

#[test]
fn warriors_blades_only_offers_targets_with_payable_equip_costs() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        inspect::has_action,
        play::{activate_first, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, permanent::CounterKind, player::ManaPayment},
    };
    for mana in ["", "1"] {
        let mut s =
            five_color_unfunded_setup(&["Warrior's Blades", "Gray Ogre", "Hill Giant", "Bear Cub"]);
        let blades = s.force_permanent_on_battlefield(0, "Warrior's Blades");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let bears = s.force_permanent_on_battlefield(0, "Bear Cub");
        set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
        set_counters(&mut s, bears, CounterKind::PlusOnePlusOne, 4);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, mana);
        activate_first(&mut s, blades);
        let offered = |id| {
            has_action(
                &s,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == id),
            )
        };
        assert!(!offered(ogre));
        assert_eq!(offered(giant), mana == "1");
        assert!(offered(bears));
        let target = if mana == "1" { giant } else { bears };
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        assert_eq!(
            s.game().characteristics(target).power,
            if mana == "1" { 7 } else { 8 }
        );
    }
}

#[test]
fn twinned_vision_draws_two_only_when_cast_from_outside_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, plant_in_graveyard},
        inspect::{top_spell, zone_of},
        play::{cast, cast_card, castable, resolve_top, select_card, settle},
    };
    use managym::agent::observation::Observation;
    use managym::state::{
        game_object::{PlayerId, Target},
        player::ManaPayment,
        zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&["Twinned Vision", "Gray Ogre", "Fork"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let hand_cast = force_new_card_in_hand(&mut s, 0, "Twinned Vision");
    let library = s.zone_size(0, ZoneType::Library);
    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, hand_cast);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 1);
    let flashback = plant_in_graveyard(&mut s, 0, "Twinned Vision");
    let discard = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "1UR");
    assert!(castable(&mut s, flashback));
    cast_card(&mut s, flashback);
    select_card(&mut s, discard);
    assert_eq!(top_spell(&s).spent.total(), 3);
    let original = top_spell(&s).object;
    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(original)));
    let library = s.zone_size(0, ZoneType::Library);
    resolve_top(&mut s);
    assert_eq!(top_spell(&s).leave_stack, LeaveStack::Normal);
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let flags: Vec<_> = obs
        .stack_objects
        .iter()
        .map(|spell| spell.flashback)
        .collect();
    assert_eq!(flags, [false, true]);
    resolve_top(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 2);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 4);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, flashback), Some(ZoneType::Exile));
}

#[test]
fn karn_announces_each_hybrid_symbol_before_paying() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{assert_choice_contract, mode_labels, top_spell},
        play::{cast_card, castable, choose_mode, settle},
    };
    use managym::state::{mana::ManaCost, player::ManaPayment, zone::ZoneType};

    for (pool, reduction, mixed, spent) in [
        ("WUBRG", false, false, 5),
        ("10", false, false, 10),
        ("2WUBRG", false, true, 6),
        ("9", true, false, 9),
    ] {
        let mut s = five_color_unfunded_setup(&["Karn, Gilded Guardian", "Geist of Saint Thalia"]);
        let geist = s.force_permanent_on_battlefield(0, "Geist of Saint Thalia");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let karn = force_new_card_in_hand(&mut s, 0, "Karn, Gilded Guardian");
        s.set_player_mana_pool(0, "9");
        assert!(
            !castable(&mut s, karn),
            "Geist cannot reduce a creature spell"
        );
        if reduction {
            let source = s.game().permanent_object(geist).unwrap();
            s.game_mut().state[source].statics = vec![CostModification::reduce(
                CostSubject::spells(CardPredicate::default()),
                ManaCost::parse("{1}"),
            )
            .into()];
        }
        s.set_player_mana_pool(0, pool);
        cast_card(&mut s, karn);
        if mixed {
            assert_choice_contract(&s);
            assert_eq!(
                mode_labels(&s),
                ["Choose {W} for {2/W}", "Choose {2} for {2/W}"]
            );
            choose_mode(&mut s, 1);
            while s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
                choose_mode(&mut s, 0);
            }
        }
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), spent);
        assert_eq!(
            s.game().state[spell.object]
                .mana_cost
                .as_ref()
                .unwrap()
                .mana_value,
            10
        );
    }

    let mut s = five_color_unfunded_setup(&[
        "Karn, Gilded Guardian",
        "Craftwork Crusher",
        "Ironheart, Clever Champion",
    ]);
    s.force_permanent_on_battlefield(0, "Craftwork Crusher");
    s.force_permanent_on_battlefield(0, "Ironheart, Clever Champion");
    let karn = force_new_card_in_hand(&mut s, 0, "Karn, Gilded Guardian");
    let first = s.zone_size(0, ZoneType::Library);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "WUBRG");
    cast_card(&mut s, karn);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Library),
        first - 3,
        "Karn counts the union of all other artifacts' colors"
    );
}

#[test]
fn gideons_memorial_mana_pays_only_for_planeswalker_spells() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{activate_first, castable, choose_mode},
    };
    use managym::{agent::observation::Observation, state::game_object::PlayerId};
    let mut s = five_color_unfunded_setup(&[
        "Gideon's Memorial",
        "Ajani, Caller of the Pride",
        "Gray Ogre",
    ]);
    let memorial = s.force_permanent_on_battlefield(0, "Gideon's Memorial");
    let ajani = force_new_card_in_hand(&mut s, 0, "Ajani, Caller of the Pride");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "1W");
    assert!(!castable(&mut s, ogre));
    assert!(castable(&mut s, ajani));
    s.allow_priority_floats();
    activate_first(&mut s, memorial);
    choose_mode(&mut s, 3);
    assert!(!castable(&mut s, ogre));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        observation.agent.pooled_mana_classes[0]
            .restriction
            .as_deref(),
        Some("planeswalker spells")
    );
}

#[test]
fn loot_counts_signed_distinct_powers_through_the_mana_planner() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand,
            until_end_of_turn,
        },
        inspect::top_spell,
        play::{cast_card, castable},
    };
    use managym::state::{effect::Modification, player::ManaPayment};
    let mut s =
        five_color_unfunded_setup(&["Loot, the Nexus", "Bear Cub", "Gray Ogre", "Lightning Bolt"]);
    let loot = s.force_permanent_on_battlefield(0, "Loot, the Nexus");
    clear_summoning_sickness(&mut s, loot);
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(&mut s, bear, Modification::pump(0, 1));
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::ModifyPt {
            power: -4,
            toughness: 0,
        },
    );
    s.set_player_mana_pool(0, "");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    assert!(castable(&mut s, bolt));
    cast_card(&mut s, bolt);
    assert!(s.choose_target(managym::state::game_object::Target::Player(
        managym::state::game_object::PlayerId(1)
    )));
    assert_eq!(top_spell(&s).spent.total(), 1);
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        1,
        "the 2/2 and 2/3 share one power; the -2/2 contributes another"
    );
}

#[test]
fn omnipresence_and_omniscience_share_one_free_cast_offer() {
    use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
    use managym::{agent::observation::Observation, state::game_object::PlayerId};

    let mut s =
        five_color_unfunded_setup(&["Omnipresence", "Omniscience", "Bear Cub", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Omnipresence");
    s.force_permanent_on_battlefield(0, "Bear Cub");
    force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");

    let cast_prices = |s: &mut Scenario| {
        s.game_mut().scenario_refresh_priority().unwrap();
        Observation::for_player(s.game(), PlayerId(0))
            .action_space
            .actions
            .into_iter()
            .filter_map(|offer| offer.route_mana_value)
            .collect::<Vec<_>>()
    };
    assert_eq!(cast_prices(&mut s), [1, 0]);

    s.force_permanent_on_battlefield(0, "Omniscience");
    assert_eq!(cast_prices(&mut s), [1, 0]);
}

#[test]
fn omnipresence_returns_priority_to_the_active_player_and_keeps_spell_timing() {
    use crate::support::{
        game::{force_new_card_in_hand, response_priority_setup},
        inspect::{card_of, top_spell, zone_of},
        play::{cast, cast_card, castable, choose, resolve_top},
    };
    use managym::{
        agent::action::Action,
        flow::cast_permission::PlayRoute,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s =
        response_priority_setup(&["Omnipresence", "Bear Cub", "Lightning Bolt", "Disenchant"]);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Bear Cub");
    }
    let creature = force_new_card_in_hand(&mut s, 0, "Bear Cub");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let removal = force_new_card_in_hand(&mut s, 1, "Disenchant");
    s.set_player_mana_pool(0, "5GGG");
    cast(&mut s, "Omnipresence");
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert!(
        castable(&mut s, creature),
        "the empty stack allows a creature spell"
    );
    let presence = s.battlefield_permanents_named(0, "Omnipresence")[0];
    let presence_card = card_of(&s, presence);
    choose(&mut s, |a| {
        matches!(a, Action::CastSpell {
        object, route: Some(PlayRoute::Static { source, .. }), ..
    } if *object == bolt && *source == presence_card)
    });
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(top_spell(&s).spent.is_empty());
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(
        !castable(&mut s, creature),
        "the free route doesn't grant flash"
    );
    s.pass_priority();
    assert!(castable(&mut s, removal));
    cast_card(&mut s, removal);
    assert_eq!(top_spell(&s).targets, [Target::Permanent(presence)]);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, presence_card), Some(ZoneType::Graveyard));
    s.assert_life(1, 20);
    resolve_top(&mut s);
    s.assert_life(1, 17);
}

#[test]
fn omnipresence_excludes_other_alternative_costs_but_keeps_additional_costs() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, top_spell, zone_of},
        play::{castable, choose, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::cast_permission::PlayRoute,
        state::{card::SpellProfile, game_object::Target, player::ManaPayment, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Omnipresence",
        "Bear Cub",
        "Path of Peril",
        "Into the Roil",
        "Thrill of Possibility",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let presence = s.force_permanent_on_battlefield(0, "Omnipresence");
    let presence = card_of(&s, presence);
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Bear Cub");
    }
    let free = |action: &Action, card| {
        matches!(action, Action::CastSpell {
        object, route: Some(PlayRoute::Static { source, .. }), ..
    } if *object == card && *source == presence)
    };

    let path = force_new_card_in_hand(&mut s, 0, "Path of Peril");
    s.set_player_mana_pool(0, "4WB");
    assert!(castable(&mut s, path));
    let offers = &s.action_space().actions;
    assert!(offers.iter().any(|a| free(a, path)));
    assert!(offers.iter().any(|a| matches!(a, Action::CastSpell {
        object, profile: SpellProfile::Cleaved, route: None, ..
    } if *object == path)));
    assert!(!offers.iter().any(|a| free(a, path)
        && matches!(
            a,
            Action::CastSpell {
                profile: SpellProfile::Cleaved,
                ..
            }
        )));

    let roil = force_new_card_in_hand(&mut s, 0, "Into the Roil");
    s.set_player_mana_pool(0, "3U");
    assert!(castable(&mut s, roil));
    choose(&mut s, |a| free(a, roil));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(bear)));
    assert!(top_spell(&s).kicked);
    assert_eq!(top_spell(&s).spent.total(), 2);
    settle(&mut s);

    let mut s = five_color_unfunded_setup(&["Omnipresence", "Bear Cub", "Thrill of Possibility"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Omnipresence");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Bear Cub");
    }
    let thrill = force_new_card_in_hand(&mut s, 0, "Thrill of Possibility");
    assert!(!castable(&mut s, thrill), "no other card to discard");
    let discard = force_new_card_in_hand(&mut s, 0, "Plains");
    assert!(castable(&mut s, thrill));
    crate::support::play::cast_card(&mut s, thrill);
    if s.action_space().kind == ActionSpaceKind::Discard {
        select_card(&mut s, discard);
    }
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert!(top_spell(&s).spent.mana().is_empty());
    settle(&mut s);
}

#[test]
fn omnipresence_free_cast_fixes_x_at_zero_even_with_mana_available() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, top_spell},
        play::{choose, settle},
    };
    use managym::{agent::action::Action, flow::cast_permission::PlayRoute};

    let mut s = five_color_unfunded_setup(&["Omnipresence", "Bear Cub", "Fblthp, Knows the Way"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Omnipresence");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Bear Cub");
    }
    let card = force_new_card_in_hand(&mut s, 0, "Fblthp, Knows the Way");
    s.set_player_mana_pool(0, "5GG");
    s.game_mut().scenario_refresh_priority().unwrap();
    let enchantment = card_of(&s, enchantment);
    choose(&mut s, |action| {
        matches!(action,
            Action::CastSpell { object, route: Some(PlayRoute::Static { source, .. }), .. }
                if *object == card && *source == enchantment
        )
    });
    let spell = top_spell(&s);
    assert_eq!(spell.x, 0);
    assert_eq!(spell.spent.total(), 0);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 2);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Fblthp, Knows the Way")
            .len(),
        1
    );
}

#[test]
fn thalia_taxes_omnipresence_free_casts() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::top_spell,
        play::{cast_card, castable, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        player::ManaPayment,
    };
    let mut s = five_color_unfunded_setup(&[
        "Thalia, the Survivor",
        "Omnipresence",
        "Bear Cub",
        "Geist of Saint Thalia",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Omnipresence");
    s.force_permanent_on_battlefield(1, "Thalia, the Survivor");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "1");
    assert!(!castable(&mut s, bolt), "one creature is needed");
    s.force_permanent_on_battlefield(0, "Bear Cub");
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, bolt), "the tax still applies");
    s.set_player_mana_pool(0, "1");
    assert!(castable(&mut s, bolt));
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_spell(&s).spent.total(), 1);
    settle(&mut s);

    s.force_permanent_on_battlefield(0, "Geist of Saint Thalia");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(castable(&mut s, bolt), "the reducer can remove the tax");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_spell(&s).spent.total(), 0);
}

#[test]
fn proft_needs_threshold_to_cast_but_not_to_activate() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_card},
        inspect::{can_activate_card, zone_of},
        play::{activate_card, castable, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Proft, Sinister Mastermind", "Gray Ogre"]);
    let proft = force_new_card_in_hand(&mut s, 0, "Proft, Sinister Mastermind");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2B");
    assert!(!castable(&mut s, proft));
    assert!(can_activate_card(&mut s, proft));
    activate_card(&mut s, proft, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, proft), Some(ZoneType::Graveyard));
    assert_eq!(s.game().characteristics(ogre).power, -1);
    let proft = force_new_card_in_hand(&mut s, 0, "Proft, Sinister Mastermind");
    for _ in 0..6 {
        let card = force_new_card_in_hand(&mut s, 0, "Island");
        move_card(&mut s, card, ZoneType::Graveyard);
    }
    s.set_player_mana_pool(0, "2B");
    assert!(castable(&mut s, proft));
}

#[test]
fn proft_needs_seven_other_cards_when_cast_from_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::zone_of,
        play::{cast_card, castable, settle},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let name = "Proft, Sinister Mastermind";
    let mut s = five_color_setup(&[name, "Muldrotha, the Gravetide"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Muldrotha, the Gravetide");
    let proft = plant_in_graveyard(&mut s, 0, name);
    for _ in 0..6 {
        plant_in_graveyard(&mut s, 0, "Island");
    }
    assert!(
        !castable(&mut s, proft),
        "Proft can't count itself toward threshold"
    );
    plant_in_graveyard(&mut s, 0, "Island");
    assert!(castable(&mut s, proft));
    cast_card(&mut s, proft);
    settle(&mut s);
    assert_eq!(zone_of(&s, proft), Some(ZoneType::Battlefield));
    s.assert_zone_size(0, ZoneType::Graveyard, 7);
}

#[test]
fn emrakul_land_grant_ends_on_cast_and_survives_uncast_departure() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_card},
        inspect::{tapped, top_spell, zone_of},
        play::{activate_card, cast_card, settle},
    };
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::effect, observation_rows::InputRows,
        },
        state::{
            game_object::{PlayerId, Target},
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    for cast in [false, true] {
        let mut s = five_color_unfunded_setup(&["Emrakul, the Exigent Doom"]);
        let emrakul = force_new_card_in_hand(&mut s, 0, "Emrakul, the Exigent Doom");
        let land = s.force_permanent_on_battlefield(0, "Island");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3");
        activate_card(&mut s, emrakul, 0);
        assert!(s.choose_target(Target::Permanent(land)));
        settle(&mut s);
        assert_eq!(zone_of(&s, emrakul), Some(ZoneType::Exile));
        assert_eq!(s.game().characteristics(land).activated_abilities.len(), 1);
        if cast {
            s.set_player_mana_pool(0, "8");
            assert!(!tapped(&s, land));
            cast_card(&mut s, emrakul);
            assert!(tapped(&s, land));
            assert_eq!(top_spell(&s).spent.total(), 10);
            assert!(s
                .game()
                .characteristics(land)
                .activated_abilities
                .is_empty());
            settle(&mut s);
            assert!(!tapped(&s, land));
        } else {
            move_card(&mut s, emrakul, ZoneType::Graveyard);
            assert_eq!(s.game().characteristics(land).activated_abilities.len(), 1);
            let observation = Observation::for_player(s.game(), PlayerId(1));
            let [grant] = observation.shared_effects.as_deref().unwrap() else {
                panic!("the land must retain its one mana grant");
            };
            assert!(grant.source.is_none());
            let rows = InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
            assert_eq!(rows.row("effects", 0)[effect::DURATION], 5.0);
            assert_eq!(rows.row("effects", 0)[effect::SOURCE], 0.0);
            assert!(rows.row("effects", 0)[effect::SOURCE_DEFINITION] > 0.0);
            assert_eq!(rows.row("effects", 0)[effect::MEMBER_COUNT], 1.0);
        }
    }
}

#[test]
fn null_summoner_reveals_then_grants_threshold_color_freedom() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, force_new_card_in_hand, move_card},
        inspect::{offered_cards, zone_of},
        play::{cast, castable, resolve_top, select_card, settle, target_opponent},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Null Summoner", "Gray Ogre", "Lightning Bolt"]);
    clear_hand(&mut s, 1);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let land = force_new_card_in_hand(&mut s, 1, "Island");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "2UB");
    cast(&mut s, "Null Summoner");
    resolve_top(&mut s);
    target_opponent(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), [bolt]);
    select_card(&mut s, bolt);
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "U");
    assert!(!castable(&mut s, bolt));
    for _ in 0..7 {
        let card = force_new_card_in_hand(&mut s, 0, "Island");
        move_card(&mut s, card, ZoneType::Graveyard);
    }
    assert!(castable(&mut s, bolt));
}

#[test]
fn molten_tide_funds_a_cast_from_a_single_mountain_until_cleanup() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{find_owned_card_off_battlefield, top_spell},
        play::{cast_card, castable, settle, target_opponent},
    };
    use managym::{flow::turn::StepKind, state::player::ManaPayment};
    let mut s = five_color_unfunded_setup(&["Pyre Rhymer", "Burst Lightning", "Lightning Strike"]);
    enter_battlefield(&mut s, "Pyre Rhymer");
    settle(&mut s);
    let tide = find_owned_card_off_battlefield(&s, 0, "Molten Tide");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, tide);
    settle(&mut s);
    let strike = force_new_card_in_hand(&mut s, 0, "Lightning Strike");
    assert!(castable(&mut s, strike));
    cast_card(&mut s, strike);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let second = force_new_card_in_hand(&mut s, 0, "Lightning Strike");
    assert!(!castable(&mut s, second));
}

#[test]
fn uldaros_exiles_distinct_types_and_limits_the_total_mana_value_of_casts() {
    use crate::support::{
        game::{plant_in_graveyard, response_priority_setup},
        inspect::{card_of, hand, offered_cards, offered_targets, zone_of},
        play::{cast, choose, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{ObjectKind, Target},
            zone::ZoneType,
        },
    };

    let mut s = response_priority_setup(&[
        "Uldaros Theorix",
        "Divination",
        "Gray Ogre",
        "Bear Cub",
        "Lightning Bolt",
        "Pacifism",
    ]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let bear = plant_in_graveyard(&mut s, 0, "Bear Cub");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let draw = plant_in_graveyard(&mut s, 0, "Divination");
    let aura = plant_in_graveyard(&mut s, 0, "Pacifism");
    cast(&mut s, "Uldaros Theorix");
    resolve_top(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Uldaros Theorix").len(),
        1
    );
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(bear)));

    let mut single = s.clone();
    choose(&mut single, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut single);
    let [ogre_copy] = offered_cards(&single)[..] else {
        panic!("only the selected Ogre is copied");
    };
    select_card(&mut single, ogre_copy);
    settle(&mut single);
    assert_eq!(zone_of(&single, ogre), Some(ZoneType::Exile));
    assert_eq!(zone_of(&single, bear), Some(ZoneType::Graveyard));
    let [token] = single.battlefield_permanents_named(0, "Gray Ogre")[..] else {
        panic!("the Ogre spell copy resolves as a permanent");
    };
    let token_card = card_of(&single, token);
    assert_eq!(single.game().state[token_card].kind(), ObjectKind::Token);
    cast(&mut single, "Lightning Bolt");
    assert!(single.choose_target(Target::Permanent(token)));
    settle(&mut single);
    assert!(single
        .battlefield_permanents_named(0, "Gray Ogre")
        .is_empty());
    assert_eq!(zone_of(&single, token_card), None);
    assert_eq!(zone_of(&single, ogre), Some(ZoneType::Exile));

    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    let mut decline = s.clone();
    assert!(decline.choose_target(Target::GraveyardCard(aura)));
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut decline);
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    for original in [ogre, bolt, aura] {
        assert_eq!(zone_of(&decline, original), Some(ZoneType::Exile));
    }
    assert_eq!(decline.zone_size(0, ZoneType::Exile), 3);
    assert_eq!(decline.zone_size(0, ZoneType::Graveyard), 2);
    assert!(decline
        .battlefield_permanents_named(0, "Gray Ogre")
        .is_empty());
    assert!(hand(&decline, 0).is_empty());

    assert!(s.choose_target(Target::GraveyardCard(draw)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut s);
    for name in ["Divination", "Gray Ogre"] {
        let copy = offered_cards(&s)
            .into_iter()
            .find(|&id| s.game().state[id].name == name)
            .unwrap();
        select_card(&mut s, copy);
    }
    assert!(offered_cards(&s).is_empty());
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    s.assert_life(1, 20);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
}

#[test]
fn uldaros_counts_only_the_fixed_pip_of_a_free_x_spell() {
    use crate::support::{
        game::{plant_in_graveyard, response_priority_setup},
        inspect::{offered_cards, top_spell},
        play::{cast, choose, resolve_top, select_card, settle, target_opponent},
    };
    use managym::{agent::action::Action, state::game_object::Target};

    let mut s = response_priority_setup(&[
        "Uldaros Theorix",
        "Serra Angel",
        "Ajani's Anguish",
        "Lightning Bolt",
    ]);
    let angel = plant_in_graveyard(&mut s, 0, "Serra Angel");
    let anguish = plant_in_graveyard(&mut s, 0, "Ajani's Anguish");
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "8UBBR");
    cast(&mut s, "Uldaros Theorix");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(angel)));
    assert!(s.choose_target(Target::GraveyardCard(anguish)));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    resolve_top(&mut s);
    let angel_copy = offered_cards(&s)
        .into_iter()
        .find(|&id| s.game().state[id].name == "Serra Angel")
        .unwrap();
    select_card(&mut s, angel_copy);
    let [anguish_copy] = offered_cards(&s)[..] else {
        panic!("the X spell fits the remaining one mana value");
    };
    assert_eq!(s.game().state[anguish_copy].name, "Ajani's Anguish");
    select_card(&mut s, anguish_copy);

    let spell = top_spell(&s);
    assert_eq!(spell.x, 0);
    assert_eq!(spell.spent.total(), 0);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 1);
    let life = s.life(1);
    resolve_top(&mut s);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, life);
    assert_eq!(s.battlefield_permanents_named(0, "Serra Angel").len(), 1);
}

#[test]
fn uldaros_does_nothing_without_a_nonland_target_or_without_being_cast() {
    use crate::support::{
        game::{plant_in_graveyard, response_priority_setup},
        inspect::zone_of,
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = response_priority_setup(&["Uldaros Theorix", "Gray Ogre", "Zombify"]);
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    let mut reanimated = s.clone();
    let sphinx = plant_in_graveyard(&mut reanimated, 0, "Uldaros Theorix");
    let ogre = plant_in_graveyard(&mut reanimated, 0, "Gray Ogre");
    cast(&mut reanimated, "Zombify");
    assert!(reanimated.choose_target(Target::GraveyardCard(sphinx)));
    settle(&mut reanimated);
    assert_eq!(zone_of(&reanimated, sphinx), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&reanimated, ogre), Some(ZoneType::Graveyard));
    assert_eq!(reanimated.zone_size(0, ZoneType::Exile), 0);

    let sphinx = cast(&mut s, "Uldaros Theorix");
    settle(&mut s);
    assert_eq!(zone_of(&s, sphinx), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    assert_eq!(s.zone_size(0, ZoneType::Exile), 0);
}

#[test]
fn uldaros_matches_card_types_and_casts_copies_under_one_budget() {
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        inspect::{assert_choice_contract, offered_cards, offered_targets, zone_of},
        play::{cast, resolve_top, select_card, settle},
    };
    use managym::state::{
        game_object::{ObjectKind, Target},
        player::ManaPayment,
        zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&[
        "Uldaros Theorix",
        "Ironheart, Clever Champion",
        "Gray Ogre",
        "Bear Cub",
        "Lightning Strike",
    ]);
    let ironheart = plant_in_graveyard(&mut s, 0, "Ironheart, Clever Champion");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let bear = plant_in_graveyard(&mut s, 0, "Bear Cub");
    let voice = plant_in_graveyard(&mut s, 0, "Lightning Strike");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "3UBB");
    cast(&mut s, "Uldaros Theorix");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(ironheart)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(bear)));
    assert!(s.choose_target(Target::GraveyardCard(voice)));
    resolve_top(&mut s);
    assert_choice_contract(&s);
    let copies = offered_cards(&s);
    let ironheart_copy = copies
        .iter()
        .copied()
        .find(|&id| s.game().state[id].name == "Ironheart, Clever Champion")
        .unwrap();
    assert_eq!(s.game().state[ironheart_copy].kind(), ObjectKind::SpellCopy);
    select_card(&mut s, ironheart_copy);
    assert_eq!(zone_of(&s, ironheart), Some(ZoneType::Exile));
    assert!(offered_cards(&s).is_empty(), "only one mana value remains");
    settle(&mut s);
    let [copy] = &s.battlefield_permanents_named(0, "Ironheart, Clever Champion")[..] else {
        panic!("permanent copy should resolve");
    };
    assert_eq!(
        s.game().state[crate::support::inspect::card_of(&s, *copy)].kind(),
        ObjectKind::Token
    );
}

#[test]
fn twinned_vision_flashback_hybrid_is_announced_before_colored_reduction() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, plant_in_graveyard},
        inspect::top_spell,
        play::{cast_card, castable, select_card},
    };
    use managym::state::{mana::ManaCost, player::ManaPayment};
    let mut s =
        five_color_unfunded_setup(&["Twinned Vision", "Gray Ogre", "Geist of Saint Thalia"]);
    let vision = plant_in_graveyard(&mut s, 0, "Twinned Vision");
    let discard = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1U");
    assert!(!castable(&mut s, vision));

    let reducer = s.force_permanent_on_battlefield(0, "Geist of Saint Thalia");
    let reducer = s.game().permanent_object(reducer).unwrap();
    s.game_mut().state[reducer].statics = vec![CostModification::reduce(
        CostSubject::spells(CardPredicate::default()),
        ManaCost::parse("{U}"),
    )
    .into()];
    assert!(castable(&mut s, vision));
    cast_card(&mut s, vision);
    select_card(&mut s, discard);
    assert_eq!(top_spell(&s).spent.total(), 2);
}

#[test]
fn samut_locks_spell_and_nonmana_offers_while_a_spell_is_on_stack() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{can_activate_card, can_cast, tapped, zone_of},
        play::{activate_card, cast_card, choose, resolve_top, settle, tap_for_mana},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{game_object::PlayerId, player::ManaPayment, target::Target, zone::ZoneType},
    };
    let mut s = five_color_unfunded_setup(&[
        "Samut, Tyrant of Naktamun",
        "Lightning Bolt",
        "Proft, Sinister Mastermind",
        "Sozin's Comet",
        "Bear Cub",
        "Unflinching Hortimancer",
    ]);
    s.advance_to_active_step(1, StepKind::Main);
    let samut = s.force_permanent_on_battlefield(0, "Samut, Tyrant of Naktamun");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    let warded = s.force_permanent_on_battlefield(1, "Unflinching Hortimancer");
    let swamp = s.force_permanent_on_battlefield(1, "Swamp");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let first_bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let proft = force_new_card_in_hand(&mut s, 1, "Proft, Sinister Mastermind");
    let comet = force_new_card_in_hand(&mut s, 1, "Sozin's Comet");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "R");
    s.set_player_mana_pool(1, "2RRBB");
    s.allow_priority_floats();
    cast_card(&mut s, first_bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    activate_card(&mut s, proft, 0);
    assert!(s.choose_target(Target::Permanent(bear)));
    let reply = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let proft_reply = force_new_card_in_hand(&mut s, 1, "Proft, Sinister Mastermind");
    s.game_mut().scenario_refresh_priority().unwrap();
    let older = s.game().state.stack_objects.clone();
    assert_eq!(older.len(), 2);
    assert!(can_cast(&s, reply) && can_activate_card(&s, proft_reply));
    s.pass_priority();

    // Ward can counter the split-second spell without opening a response to it.
    let mut countered = s.clone();
    cast_card(&mut countered, bolt);
    assert!(countered.choose_target(Target::Permanent(warded)));
    assert_eq!(countered.game().state.stack_objects.len(), 4);
    resolve_top(&mut countered);
    assert_eq!(countered.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut countered, |action| {
        matches!(action, Action::Decline { .. })
    });
    assert_eq!(zone_of(&countered, bolt), Some(ZoneType::Graveyard));
    assert!(countered.game().state.permanents[warded].is_some());
    assert_eq!(countered.game().state.stack_objects, older);
    assert!(can_cast(&countered, reply) && can_activate_card(&countered, proft_reply));

    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let mut special_actions = s.clone();
    let locked_stack = s.game().state.stack_objects.clone();
    assert_eq!(&locked_stack[..older.len()], older.as_slice());
    if special_actions.action_space().player == Some(PlayerId(0)) {
        special_actions.pass_priority();
    }
    assert_eq!(
        special_actions.action_space().kind,
        ActionSpaceKind::Priority
    );
    assert_eq!(special_actions.action_space().player, Some(PlayerId(1)));
    assert!(
        !can_cast(&special_actions, reply) && !can_activate_card(&special_actions, proft_reply)
    );
    let mana_before = special_actions.game().state.players[1].mana_pool.total();
    tap_for_mana(&mut special_actions, swamp);
    assert!(tapped(&special_actions, swamp));
    assert_eq!(
        special_actions.game().state.players[1].mana_pool.total(),
        mana_before + 1
    );
    choose(
        &mut special_actions,
        |action| matches!(action, Action::Foretell { object, .. } if *object == comet),
    );
    assert_eq!(zone_of(&special_actions, comet), Some(ZoneType::Exile));
    assert_eq!(special_actions.game().state.stack_objects, locked_stack);
    assert_eq!(special_actions.action_space().player, Some(PlayerId(1)));
    assert!(
        !can_cast(&special_actions, reply) && !can_activate_card(&special_actions, proft_reply)
    );

    resolve_top(&mut s);
    s.assert_life(1, 17);
    assert_eq!(s.game().state.stack_objects, older);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    activate_card(&mut s, proft_reply, 0);
    assert!(s.choose_target(Target::Permanent(samut)));
    cast_card(&mut s, reply);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert_eq!(
        &s.game().state.stack_objects[..older.len()],
        older.as_slice()
    );
    settle(&mut s);
    s.assert_life(0, 14);
    assert_eq!(s.game().characteristics(bear).pt(), (-1, 1));
    assert!(s.game().state.permanents[samut].is_none());
}

#[test]
fn samut_allows_a_trigger_to_choose_targets_and_resolve_over_split_second() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{can_cast, counters_of, offered_targets},
        play::{cast_card, target_opponent},
    };
    use managym::state::{
        game_object::PlayerId, permanent::CounterKind, player::ManaPayment,
        stack_object::StackObject, target::Target,
    };
    let mut s = five_color_unfunded_setup(&[
        "Samut, Tyrant of Naktamun",
        "Primeval Bounty",
        "Bear Cub",
        "Lightning Bolt",
    ]);
    let samut = s.force_permanent_on_battlefield(0, "Samut, Tyrant of Naktamun");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    s.force_permanent_on_battlefield(0, "Primeval Bounty");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let reply = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "R");
    s.set_player_mana_pool(1, "R");

    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(samut)));
    assert!(targets.contains(&Target::Permanent(bear)));
    assert!(s.choose_target(Target::Permanent(bear)));
    assert!(matches!(s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::TriggeredAbility(trigger)]
        if trigger.targets == [Target::Permanent(bear)]));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(
        !can_cast(&s, reply),
        "the lock applies below the top of the stack"
    );
    s.pass_priority();
    assert_eq!(counters_of(&s, bear, CounterKind::PlusOnePlusOne), 3);
    s.assert_life(1, 20);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_)]
    ));
}

#[test]
fn yuriko_locks_both_players_and_rewards_the_only_attacker_at_a_player() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand,
            set_counters,
        },
        inspect::{has_action, keywords},
        play::{castable, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::{combat::AttackTarget, turn::StepKind},
        state::{card::Keyword, game_object::PlayerId, permanent::CounterKind},
    };
    for attack_planeswalker in [true, false] {
        let mut s = five_color_unfunded_setup(&[
            "Yuriko, Blade of the Mighty",
            "Gray Ogre",
            "Ajani, Caller of the Pride",
            "Burst Lightning",
        ]);
        s.force_permanent_on_battlefield(0, "Yuriko, Blade of the Mighty");
        let player_attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other_attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, player_attacker);
        clear_summoning_sickness(&mut s, other_attacker);
        let ajani = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
        set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
        let other_target = if attack_planeswalker {
            AttackTarget::Permanent(s.game().permanent_object(ajani).unwrap())
        } else {
            AttackTarget::Player(PlayerId(1))
        };
        let shock = force_new_card_in_hand(&mut s, 0, "Burst Lightning");
        let reply = force_new_card_in_hand(&mut s, 1, "Burst Lightning");
        assert!(has_action(&s, |action| matches!(
            action,
            Action::PassPriority { .. }
        )));
        s.advance_to_step(StepKind::DeclareAttackers);
        while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            choose(&mut s, |action| {
                matches!(action, Action::DeclareAttacker { permanent, attack, .. }
                if (*permanent == player_attacker && *attack == Some(AttackTarget::Player(PlayerId(1))))
                    || (*permanent == other_attacker && *attack == Some(other_target))
                    || (*permanent != player_attacker && *permanent != other_attacker && attack.is_none()))
            });
        }
        s.set_player_mana_pool(0, "R");
        s.set_player_mana_pool(1, "R");
        assert!(!castable(&mut s, shock));
        s.pass_priority();
        assert!(!castable(&mut s, reply));
        settle(&mut s);
        assert_eq!(
            keywords(&s, player_attacker).has(Keyword::DoubleStrike),
            attack_planeswalker
        );
        assert!(!keywords(&s, other_attacker).has(Keyword::DoubleStrike));
    }
}

#[test]
fn tam_proliferates_once_per_distinct_planeswalker_type() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, move_from_library, set_counters,
        },
        inspect::{assert_choice_contract, counters_of, offered_targets_with_aliases},
        play::{activate, choose, resolve_top},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            player::ManaPayment,
            zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&[
        "Tam, the Possibility",
        "Ajani Resolute",
        "Ajani, Caller of the Pride",
        "Chandra, Chill of Compliance",
        "The Theorist, Jace Beleren",
        "Gray Ogre",
    ]);
    let tam = s.force_permanent_on_battlefield(0, "Tam, the Possibility");
    clear_summoning_sickness(&mut s, tam);
    let [ajani, other_ajani, chandra, jace] = [
        (0, "Ajani Resolute"),
        (0, "Ajani, Caller of the Pride"),
        (0, "Chandra, Chill of Compliance"),
        (1, "The Theorist, Jace Beleren"),
    ]
    .map(|(seat, name)| {
        let walker = s.force_permanent_on_battlefield(seat, name);
        set_counters(&mut s, walker, CounterKind::Loyalty, 3);
        walker
    });
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    let exiled = move_from_library(&mut s, 0, "Forest", ZoneType::Exile);
    s.game_mut()
        .state
        .object_counters
        .entry(exiled)
        .or_default()
        .change(CounterKind::Croak, 1);
    s.game_mut().state.players[0]
        .counters
        .change(CounterKind::Poison, 2);
    s.game_mut().state.players[1]
        .counters
        .change(CounterKind::Poison, 1);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "WUBRG");
    activate(&mut s, tam, 0);
    resolve_top(&mut s);

    let mut eligible = [ajani, other_ajani, chandra, jace, ogre]
        .map(Target::Permanent)
        .to_vec();
    let you = Target::Player(PlayerId(0));
    let opponent = Target::Player(PlayerId(1));
    eligible.extend([you, opponent]);
    eligible.sort_unstable();

    for (permanent, player) in [(ogre, opponent), (ajani, you)] {
        assert_choice_contract(&s);
        let mut offered = offered_targets_with_aliases(&s);
        offered.sort_unstable();
        assert_eq!(offered, eligible);
        let target = Target::Permanent(permanent);
        assert!(s.choose_target(target));
        assert!(!offered_targets_with_aliases(&s).contains(&target));
        assert!(s.choose_target(player));
        choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    }

    assert!(s.game().state.suspended_decision.is_none());
    assert!(s.game().state.turn.history[0].proliferated);
    assert!(!s.game().state.turn.history[1].proliferated);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 3);
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 2);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 4);
    for unchosen in [other_ajani, chandra, jace] {
        assert_eq!(counters_of(&s, unchosen, CounterKind::Loyalty), 3);
    }
    assert_eq!(
        s.game().state.players[0].counters.get(CounterKind::Poison),
        3
    );
    assert_eq!(
        s.game().state.players[1].counters.get(CounterKind::Poison),
        2
    );
    assert_eq!(
        s.game().state.object_counters[&exiled].get(CounterKind::Croak),
        1
    );
}

#[test]
fn tam_locks_proliferations_at_resolution_and_finishes_before_priority() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_unfunded_setup, force_new_card_in_hand,
            inject_ability, set_counters,
        },
        inspect::{can_cast, card_of, counters_of, offered_targets},
        play::{activate, choose, resolve_top, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            ability::{
                Ability, Actor, Aggregate, Condition, Effect, KeywordAction, ObjectProperty,
                ObjectSelector, TriggerCondition,
            },
            card::{CardType, StaticAbility, StaticScope, StaticTypeGrant},
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            player::ManaPayment,
        },
    };

    let mut s = five_color_unfunded_setup(&[
        "Tam, the Possibility",
        "Ajani Resolute",
        "Chandra, Chill of Compliance",
        "Gray Ogre",
        "Lightning Bolt",
        "Unsummon",
    ]);
    let tam = s.force_permanent_on_battlefield(0, "Tam, the Possibility");
    let tam_object = card_of(&s, tam);
    inject_ability(
        &mut s,
        tam_object,
        Ability::Triggered {
            condition: TriggerCondition::Performs {
                who: Actor::You,
                any_of: vec![KeywordAction::Proliferate],
            },
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    let ajani = place_pw(&mut s, 0, "Ajani Resolute");
    let chandra = place_pw(&mut s, 0, "Chandra, Chill of Compliance");
    set_counters(&mut s, chandra, CounterKind::Loyalty, 3);

    // Make the first proliferation itself change the number of types, with
    // no intervening priority or state-based action needed.
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_object = card_of(&s, ogre);
    let plus = CounterKind::PlusOnePlusOne;
    set_counters(&mut s, ogre, plus, 1);
    set_counters(&mut s, ogre, CounterKind::Loyalty, 1);
    s.game_mut().state[ogre_object]
        .statics
        .push(StaticAbility::TypeGrant(StaticTypeGrant {
            scope: StaticScope::This,
            types: vec![CardType::Planeswalker],
            subtypes: vec!["Jace".into()],
            condition: Some(Condition::not(Condition::at_least(
                ObjectSelector::This.property(ObjectProperty::Counters(plus), Aggregate::Sum),
                2,
            ))),
        }));
    assert!(s.game().characteristics(ogre).has_subtype("Jace"));

    clear_summoning_sickness(&mut s, tam);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let unsummon = force_new_card_in_hand(&mut s, 1, "Unsummon");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.set_player_mana_pool(0, "WUBRG");
    s.set_player_mana_pool(1, "RU");
    activate(&mut s, tam, 0);
    s.pass_priority();
    assert!(can_cast(&s, bolt));
    assert!(can_cast(&s, unsummon));
    choose(
        &mut s,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == bolt),
    );
    assert!(s.choose_target(Target::Permanent(chandra)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[chandra].is_none());

    // Three types at activation, two at resolution, one after the first choice.
    resolve_top(&mut s);
    let assert_proliferation_choice = |s: &Scenario| {
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s
            .action_space()
            .actions
            .iter()
            .all(|action| matches!(action, Action::ChooseTarget { .. } | Action::Decline { .. })));
        assert!(offered_targets(s).contains(&Target::Permanent(ajani)));
        s.assert_life(0, 20);
    };
    assert_proliferation_choice(&s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_proliferation_choice(&s);
    assert_eq!(counters_of(&s, ogre, plus), 1);
    assert!(!s.game().state.turn.history[0].proliferated);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(counters_of(&s, ogre, plus), 2);
    assert!(!s.game().characteristics(ogre).types.is_planeswalker());
    assert_proliferation_choice(&s);
    let ajani_loyalty = counters_of(&s, ajani, CounterKind::Loyalty);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert!(s.game().state.suspended_decision.is_none());
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), ajani_loyalty);
    assert_eq!(counters_of(&s, ogre, plus), 2);
    settle(&mut s);
    s.assert_life(0, 22);
    s.pass_priority();
    assert!(can_cast(&s, unsummon));
}

#[test]
fn chandra_recovers_the_surveilled_card_and_produces_restricted_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, pin_top, set_counters},
        inspect::{hand, now, zone_of},
        play::{activate, castable, resolve_top, select_card, settle},
    };
    use managym::state::{permanent::CounterKind, player::ManaPayment, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Chandra, Chill of Compliance",
        "Opt",
        "Gray Ogre",
        "Unsummon",
    ]);
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Chill of Compliance");
    set_counters(&mut s, chandra, CounterKind::Loyalty, 3);
    let [opt]: [_; 1] = pin_top(&mut s, &["Opt"]).try_into().unwrap();
    activate(&mut s, chandra, 0);
    resolve_top(&mut s);
    select_card(&mut s, opt);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, opt)), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 1);

    let mut s =
        five_color_unfunded_setup(&["Chandra, Chill of Compliance", "Opt", "Drake Hatcher"]);
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Chill of Compliance");
    set_counters(&mut s, chandra, CounterKind::Loyalty, 3);
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    let creature = force_new_card_in_hand(&mut s, 0, "Drake Hatcher");
    s.allow_priority_floats();
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "C");
    activate(&mut s, chandra, 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    assert!(castable(&mut s, opt));
    assert!(!castable(&mut s, creature));
}

#[test]
fn confidant_recovers_only_a_surveilled_card_within_life_gained() {
    use crate::support::{
        game::{five_color_setup, pin_top, plant_in_graveyard},
        inspect::{now, zone_of},
        play::{activate_named, resolve_top, select_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, player::ManaPayment, zone::ZoneType},
    };

    let mut s = five_color_setup(&[
        "Enlightened Confidant",
        "Serra Angel",
        "Opt",
        "Fblthp, Knows the Way",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Enlightened Confidant");
    let earlier = plant_in_graveyard(&mut s, 0, "Opt");
    let card = pin_top(&mut s, &["Serra Angel"])[0];
    for _ in 0..2 {
        s.game_mut().create_token("token.food", PlayerId(0));
    }

    let mut late = s.clone();
    late.advance_to_active_step(0, StepKind::End);
    assert!(late.game().state.stack_objects.is_empty());
    late.set_player_mana_pool(0, "CC");
    activate_named(&mut late, "Food Token", 0);
    settle(&mut late);
    late.assert_life(0, 23);
    assert_eq!(zone_of(&late, now(&late, card)), Some(ZoneType::Library));

    activate_named(&mut s, "Food Token", 0);
    settle(&mut s);
    s.assert_life(0, 23);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    let mut variable = s.clone();
    let x_card = pin_top(&mut variable, &["Fblthp, Knows the Way"])[0];
    resolve_top(&mut variable);
    select_card(&mut variable, x_card);
    settle(&mut variable);
    assert_eq!(
        zone_of(&variable, now(&variable, x_card)),
        Some(ZoneType::Hand)
    );

    let mut response = s.clone();
    response.set_player_mana_pool(0, "CC");
    activate_named(&mut response, "Food Token", 0);
    assert_eq!(response.game().state.stack_objects.len(), 2);
    resolve_top(&mut response);
    response.assert_life(0, 26);
    assert_eq!(response.game().state.stack_objects.len(), 1);

    for (mut branch, destination) in [(s, ZoneType::Graveyard), (response, ZoneType::Hand)] {
        resolve_top(&mut branch);
        select_card(&mut branch, card);
        settle(&mut branch);
        assert_eq!(zone_of(&branch, now(&branch, card)), Some(destination));
        assert!(branch
            .game()
            .state
            .zones
            .contains(earlier, ZoneType::Graveyard, PlayerId(0)));
    }
}

#[test]
fn cryomancer_bounds_its_reflexive_targets_by_nonland_discards() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, pin_top},
        inspect::{hand, now, offered_targets, tapped},
        play::{cast_card, pay_rest, resolve_top, select_card, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&["Seasoned Cryomancer", "Opt", "Gray Ogre", "Bear Cub"]);
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Bear Cub");
    let cards = pin_top(&mut s, &["Opt", "Island"]);
    let cryomancer = move_to_hand(&mut s, "Seasoned Cryomancer");
    cast_card(&mut s, cryomancer);
    pay_rest(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    let cards: Vec<_> = cards.into_iter().map(|card| now(&s, card)).collect();
    select_card(&mut s, cards[0]);
    assert_eq!(hand(&s, 0).len(), 2, "the discard waits for both choices");
    select_card(&mut s, cards[1]);
    assert!(offered_targets(&s).contains(&Target::Permanent(first)));
    assert!(s.choose_target(Target::Permanent(first)));
    assert!(!offered_targets(&s).contains(&Target::Permanent(second)));
    settle(&mut s);
    assert!(tapped(&s, first));
    assert_eq!(
        s.game().state.permanents[first]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Stun),
        1
    );
    assert!(!tapped(&s, second));
}

#[test]
fn rise_loses_life_for_cards_drawn_this_way() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{hand, library},
        play::{cast_card, choose_mode, pay_rest, resolve_top},
    };
    use managym::state::zone::ZoneType;

    for remaining in [1, 3] {
        let mut s = five_color_setup(&["Rise of the Deathbringer", "Gray Ogre", "Bear Cub"]);
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Bear Cub");
        let spell = move_to_hand(&mut s, "Rise of the Deathbringer");
        for card in library(&s, 0).into_iter().skip(remaining) {
            s.game_mut().move_object(card, ZoneType::Exile);
        }
        let life = s.life(0);
        cast_card(&mut s, spell);
        choose_mode(&mut s, 0);
        pay_rest(&mut s);
        resolve_top(&mut s);
        let drawn = remaining.min(2);
        assert_eq!(hand(&s, 0).len(), drawn);
        assert_eq!(s.life(0), life - drawn as i32);
    }
}

#[test]
fn prophesied_end_uses_the_departed_targets_combat_status_and_controller() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::hand,
        play::{cast_card, choose, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::game_object::Target};

    for attacking in [false, true] {
        let mut s = five_color_setup(&["Prophesied End", "Gray Ogre"]);
        let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, creature);
        s.advance_to_step(StepKind::DeclareAttackers);
        choose(&mut s, |action| {
            matches!(
                action, Action::DeclareAttacker { permanent, attack, .. }
                    if *permanent == creature && attack.is_some() == attacking
            )
        });
        let spell = force_new_card_in_hand(&mut s, 1, "Prophesied End");
        s.set_player_mana_pool(1, "1W");
        s.game_mut().mana_payment[1] = managym::state::player::ManaPayment::Auto;
        let target_controllers_hand = hand(&s, 0).len();
        let casters_hand = hand(&s, 1).len();
        s.pass_priority();
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(&mut s);
        assert!(s.game().permanent_object(creature).is_none());
        assert_eq!(
            hand(&s, 0).len(),
            target_controllers_hand + usize::from(!attacking)
        );
        assert_eq!(hand(&s, 1).len(), casters_hand - 1);
    }
}

#[test]
fn insurgent_draws_for_a_legendary_enchantment_even_if_it_survives() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{activate, settle},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        game_object::Target,
    };

    for indestructible in [false, true] {
        let mut s = five_color_setup(&["Budding Insurgent", "Doubling Season"]);
        let creature = s.force_permanent_on_battlefield(0, "Budding Insurgent");
        let permanent = s.force_permanent_on_battlefield(1, "Doubling Season");
        let object = s.game().permanent_object(permanent).unwrap();
        let printed = &mut s.game_mut().state[object];
        printed.supertypes = vec!["Legendary".into()];
        printed.keywords = if indestructible {
            Keywords::of(&[Keyword::Indestructible])
        } else {
            Keywords::default()
        };
        activate(&mut s, creature, 0);
        assert!(s.choose_target(Target::Permanent(permanent)));
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), 1);
        assert_eq!(
            s.game().permanent_object(permanent).is_some(),
            indestructible
        );
    }
}

#[test]
fn clash_gives_the_choice_to_the_owner_and_damages_only_for_top() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{now, zone_of},
        play::{cast_card, choose_mode, pay_rest, resolve_top, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    for top in [false, true] {
        let mut s = five_color_setup(&["Clash of Elements", "Gray Ogre"]);
        let creature = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let object = s.game().permanent_object(creature).unwrap();
        let spell = move_to_hand(&mut s, "Clash of Elements");
        let life = s.life(1);
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(creature)));
        pay_rest(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        choose_mode(&mut s, usize::from(!top));
        settle(&mut s);
        if top {
            assert_eq!(
                s.game().state.zones.top(ZoneType::Library, PlayerId(1)),
                Some(now(&s, object))
            );
        }
        assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Library));
        assert_eq!(s.life(1), life - if top { 2 } else { 0 });
    }
}

#[test]
fn returned_auras_attach_only_to_permanents_already_on_the_battlefield() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, plant_in_graveyard},
        inspect::{now, zone_of},
        play::{cast_card, pay_rest, resolve_top, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    for legal in [false, true] {
        let mut s = five_color_setup(&[
            "Return to the Light Realms",
            "Pacifism",
            "Gray Ogre",
            "Ajani Resolute",
        ]);
        let aura = plant_in_graveyard(&mut s, 0, "Pacifism");
        let incoming = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        plant_in_graveyard(&mut s, 0, "Ajani Resolute");
        let existing = legal.then(|| s.force_permanent_on_battlefield(1, "Gray Ogre"));
        let spell = move_to_hand(&mut s, "Return to the Light Realms");
        cast_card(&mut s, spell);
        pay_rest(&mut s);
        resolve_top(&mut s);
        if let Some(existing) = existing {
            assert!(s.choose_target(Target::Permanent(existing)));
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, now(&s, incoming)), Some(ZoneType::Battlefield));
        if let Some(existing) = existing {
            let permanent = s.game().state.permanent_of(now(&s, aura)).unwrap();
            assert_eq!(
                s.game().state.permanents[permanent]
                    .as_ref()
                    .unwrap()
                    .attached_object(),
                s.game().permanent_object(existing)
            );
        } else {
            assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
        }
        let walker = s.battlefield_permanents_named(0, "Ajani Resolute")[0];
        assert_eq!(
            s.game().state.permanents[walker]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::Loyalty),
            2
        );
    }
}

#[test]
fn kindred_judgment_chooses_from_the_rules_vocabulary() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        play::{cast_card, choose_entry_value, pay_rest, resolve_top, settle},
    };

    let mut s = five_color_setup(&["Kindred Judgment", "Gray Ogre", "Bear Cub"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let spell = move_to_hand(&mut s, "Kindred Judgment");
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Ogre");
    settle(&mut s);
    assert!(s.game().permanent_object(ogre).is_some());
    assert!(s.game().permanent_object(bear).is_none());
}

#[test]
fn hapatra_reads_mana_value_of_cards_in_her_graveyard() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, plant_in_graveyard},
        play::{cast_card, pay_rest, resolve_top, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&[
        "Hapatra, the Desert Fang",
        "Gray Ogre",
        "Hexhaven Invigorator",
        "Chandra, Chill of Compliance",
    ]);
    let ally = s.force_permanent_on_battlefield(0, "Hexhaven Invigorator");
    let enemy = s.force_permanent_on_battlefield(1, "Hexhaven Invigorator");
    plant_in_graveyard(&mut s, 0, "Chandra, Chill of Compliance");
    let hapatra = move_to_hand(&mut s, "Hapatra, the Desert Fang");
    cast_card(&mut s, hapatra);
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert!(!s.choose_target(Target::Permanent(ally)));
    assert!(s.choose_target(Target::Permanent(enemy)));
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[enemy]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::MinusOneMinusOne),
        3
    );
}

#[test]
fn extrapolate_reveals_exactly_two_different_outside_game_cards() {
    use crate::support::{
        game::{deck, force_new_card_in_hand, Scenario},
        inspect::{assert_choice_contract, hand},
        play::{cast_card, resolve_top, select_card, settle},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::turn::StepKind,
        state::{
            game_object::PlayerId,
            player::{DecklistDisclosure, ManaPayment},
        },
    };

    let mut s = Scenario::with_sideboards(
        deck(&[("Swamp", 35), ("Extrapolate the Impossible", 4)]),
        deck(&[("Island", 40)]),
        deck(&[("Gray Ogre", 2), ("Bear Cub", 1), ("Opt", 1)]),
        deck(&[]),
        161,
    );
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1B");
    let spell = force_new_card_in_hand(&mut s, 0, "Extrapolate the Impossible");
    let before = hand(&s, 0).len();
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(Observation::for_player(s.game(), PlayerId(1))
        .agent_sideboard
        .is_empty());
    assert_choice_contract(&s);

    let sideboard = &s.game().state.players[0].sideboard;
    let copies: Vec<_> = sideboard
        .iter()
        .map(|&card| s.game().state.object_of(card))
        .collect();
    let named = |s: &Scenario, wanted: &str| {
        let obs = Observation::for_player(s.game(), PlayerId(0));
        let id = obs
            .agent_sideboard
            .iter()
            .find(|card| card.name == wanted)
            .unwrap()
            .candidate_id;
        copies
            .iter()
            .copied()
            .find(|&object| {
                let card = s.game().state.card_id(object).unwrap();
                s.game().state.cards[card].public_id.0 as i32 == id
            })
            .unwrap()
    };
    let ogre = named(&s, "Gray Ogre");
    let bear = named(&s, "Bear Cub");
    select_card(&mut s, ogre);
    assert_eq!(s.action_space().actions.len(), 2);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|action| matches!(action, Action::SelectCard { .. })));
    assert!(Observation::for_player(s.game(), PlayerId(1))
        .agent_sideboard
        .is_empty());
    select_card(&mut s, bear);

    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let revealed = Observation::for_player(s.game(), PlayerId(1));
    let names: std::collections::BTreeSet<_> = revealed
        .agent_sideboard
        .iter()
        .map(|card| card.name.as_str())
        .collect();
    assert_eq!(names, ["Gray Ogre", "Bear Cub"].into_iter().collect());
    assert!(revealed.validate());
    let config = managym::agent::observation_encoder::ObservationEncoderConfig::default();
    managym::agent::observation_rows::InputRows::read(&revealed, &config).unwrap();
    assert_choice_contract(&s);
    select_card(&mut s, bear);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before);
    assert!(hand(&s, 0)
        .iter()
        .any(|&object| s.game().state[object].name == "Bear Cub"));
    assert_eq!(s.game().state.zones.zone_of(ogre), None);
    assert!(Observation::for_player(s.game(), PlayerId(1))
        .agent_sideboard
        .is_empty());
}

#[test]
fn curse_marred_demon_tutors_then_discards_identically_in_forks() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, move_to_hand},
        inspect::{hand, now, offered_cards, zone_of},
        play::{cast_card, pay_rest, resolve_top, select_card, settle},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["Curse-Marred Demon", "Opt", "Gray Ogre"]);
    let known = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let tutor = crate::support::inspect::library(&s, 0)
        .into_iter()
        .find(|&object| s.game().state[object].name == "Opt")
        .unwrap();
    let demon = move_to_hand(&mut s, "Curse-Marred Demon");
    cast_card(&mut s, demon);
    pay_rest(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert!(offered_cards(&s).contains(&tutor));
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| {
            matches!(
                action, Action::SelectCard { object, .. } if *object == tutor
            )
        })
        .unwrap();
    let mut fork = s.game().clone();
    fork.step(index).unwrap();
    select_card(&mut s, tutor);
    assert_eq!(
        s.game().state.deterministic_hash(),
        fork.state.deterministic_hash()
    );
    settle(&mut s);
    // The random card is discarded (CR 701.9a), not merely moved.
    assert_eq!(s.game().state.turn.history[0].cards_discarded, 1);
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(
        [known, tutor]
            .into_iter()
            .filter(|&object| { zone_of(&s, now(&s, object)) == Some(ZoneType::Graveyard) })
            .count(),
        1
    );
}

#[test]
fn arc_collects_both_answers_before_discarding_or_drawing() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, move_to_hand},
        inspect::{assert_choice_contract, find_owned_card_off_battlefield, hand},
        play::{cast_card, choose_mode, pay_rest, resolve_top, settle},
    };
    use managym::state::game_object::PlayerId;

    let mut s = five_color_setup(&["Variable Chaser", "Opt"]);
    let chaser = move_to_hand(&mut s, "Variable Chaser");
    cast_card(&mut s, chaser);
    pay_rest(&mut s);
    settle(&mut s);
    let arc = find_owned_card_off_battlefield(&s, 0, "Arc of Fortune");
    let first = force_new_card_in_hand(&mut s, 0, "Opt");
    let second = force_new_card_in_hand(&mut s, 1, "Opt");
    cast_card(&mut s, arc);
    pay_rest(&mut s);
    resolve_top(&mut s); // Variable Chaser’s prowess.
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(hand(&s, 0), [first]);
    assert_eq!(hand(&s, 1), [second]);
    assert_choice_contract(&s);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 7);
    assert_eq!(hand(&s, 1).len(), 7);
}

#[test]
fn invigorator_searches_after_lethal_damage() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{offered_cards, tapped},
        play::{cast_card, choose, choose_mode, pay_rest, resolve_top, select_card, settle},
    };
    use managym::agent::action::Action;

    let mut s = five_color_setup(&["Hexhaven Invigorator", "Blasphemous Act"]);
    let creature = s.force_permanent_on_battlefield(0, "Hexhaven Invigorator");
    let spell = move_to_hand(&mut s, "Blasphemous Act");
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert!(s.game().permanent_object(creature).is_none());
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    let land = offered_cards(&s)[0];
    let name = s.game().state[land].name.clone();
    select_card(&mut s, land);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    let permanent = s.battlefield_permanents_named(0, &name)[0];
    assert!(tapped(&s, permanent));
}

#[test]
fn chandra_uses_announced_x_and_her_emblem_draws_after_she_leaves() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, set_counters},
        inspect::{counters_of, hand, tapped},
        play::{activate, cast_card, choose_mode, pay_rest, resolve_top, settle},
    };
    use managym::{
        agent::observation::Observation,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            zone::ZoneType,
        },
    };

    let chandra = "Chandra, Chill of Compliance";
    let mut s = five_color_setup(&[chandra, "Gray Ogre"]);
    let planeswalker = s.force_permanent_on_battlefield(0, chandra);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, planeswalker, CounterKind::Loyalty, 3);
    activate(&mut s, planeswalker, 2);
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(counters_of(&s, planeswalker, CounterKind::Loyalty), 1);
    assert!(!tapped(&s, ogre));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 2);

    let mut s = five_color_setup(&[chandra, "Gray Ogre"]);
    let planeswalker = s.force_permanent_on_battlefield(0, chandra);
    set_counters(&mut s, planeswalker, CounterKind::Loyalty, 6);
    activate(&mut s, planeswalker, 3);
    settle(&mut s);
    assert!(s.game().permanent_object(planeswalker).is_none());
    let obs = Observation::for_player(s.game(), PlayerId(1));
    assert!(obs
        .opponent_cards
        .iter()
        .any(|row| row.zone == ZoneType::Command
            && row.characteristics.name == "Emblem — Chandra, Chill of Compliance"));
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_card(&mut s, ogre);
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    settle(&mut s);
}

#[test]
fn hall_of_echoes_copies_only_copiable_values_and_cleanup_restores_legend_rule() {
    use crate::support::{
        game::{enter_battlefield, set_counters},
        inspect::{card_of, counters, permanent, permanent_of, tapped, zone_of},
        play::{activate, cast, cast_clone_as, pass_until, resolve_top, select_card, settle},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        flow::{event::GameEvent, turn::StepKind},
        state::{
            card::Keyword,
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            zone::ZoneType,
        },
    };

    let mut s = auto_setup(&[
        "Hall of Echoes",
        "Loot, the Anomaly",
        "Clone",
        "Embercleave",
    ]);
    let hall = enter_battlefield(&mut s, "Hall of Echoes");
    let object = s.game().permanent_object(hall).unwrap();
    let loot = enter_battlefield(&mut s, "Loot, the Anomaly");
    let loot_card = card_of(&s, loot);
    let mut no_exemption = s.clone();
    let clone_card = cast(&mut no_exemption, "Clone");
    resolve_top(&mut no_exemption);
    assert!(no_exemption.choose_target(Target::Permanent(loot)));
    assert_eq!(
        no_exemption.action_space().kind,
        ActionSpaceKind::LegendRule
    );
    assert!(no_exemption.game().state.stack_objects.is_empty());
    select_card(&mut no_exemption, loot_card);
    assert_eq!(
        zone_of(&no_exemption, clone_card),
        Some(ZoneType::Graveyard)
    );

    cast(&mut s, "Embercleave");
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(loot)));
    settle(&mut s);
    s.game_mut().state.permanents[loot].as_mut().unwrap().tap();
    set_counters(&mut s, loot, CounterKind::PlusOnePlusOne, 2);
    activate(&mut s, hall, 0);
    assert!(s.choose_target(Target::Permanent(loot)));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&s, loot_card), Some(ZoneType::Battlefield));
    let view = s.game().characteristics(hall);
    assert_eq!(
        (view.name.as_str(), view.power, view.toughness),
        ("Loot, the Anomaly", -2, 4)
    );
    assert!(view.is_legendary && !view.is_land());
    assert!(!view.keywords.has(Keyword::DoubleStrike));
    assert_eq!(counters(&s, hall), 0);
    assert!(!tapped(&s, hall));
    let cleave = s.battlefield_permanents_named(0, "Embercleave")[0];
    assert_eq!(permanent(&s, cleave).attached_object(), Some(loot_card));
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        let hall_row = observation
            .agent_permanents
            .iter()
            .chain(&observation.opponent_permanents)
            .find(|row| row.object_id == Some(s.game().state[object].id.0 as i32))
            .unwrap();
        assert!(hall_row.copy.is_some());
        assert_eq!(hall_row.characteristics.name, "Loot, the Anomaly");
    }

    let clone_card = cast_clone_as(&mut s, hall);
    let clone = permanent_of(&s, clone_card).unwrap();
    let view = s.game().characteristics(clone);
    assert_eq!(
        (view.name.as_str(), view.power, view.toughness),
        ("Loot, the Anomaly", -2, 4)
    );
    assert!(view.is_legendary);
    assert_eq!(
        s.battlefield_permanents_named(0, "Loot, the Anomaly"),
        [loot, clone]
    );
    s.advance_to_active_step(0, StepKind::End);
    s.drain_events();
    resolve_top(&mut s);
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    assert_eq!(s.game().characteristics(hall).name, "Hall of Echoes");
    assert_eq!(s.game().permanent_object(hall), Some(object));
    select_card(&mut s, loot_card);
    assert_eq!(zone_of(&s, clone_card), Some(ZoneType::Graveyard));
    assert_eq!(
        s.battlefield_permanents_named(0, "Loot, the Anomaly"),
        [loot]
    );
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.game().state.stack_objects.is_empty());
    s.pass_priority();
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.pass_priority();
    let cleanup_steps = s
        .drain_events()
        .into_iter()
        .filter(|event| {
            matches!(
                event,
                GameEvent::StepStarted {
                    step: StepKind::Cleanup
                }
            )
        })
        .count();
    assert_eq!(cleanup_steps, 2);
}

#[test]
fn hall_of_echoes_uses_the_last_resolved_copy_in_each_fork() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::permanent_of,
        play::{activate, cast_clone_as, pay_rest, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Hall of Echoes", "Gray Ogre", "Rune-Sealed Wall", "Clone"]);
    let hall = enter_battlefield(&mut s, "Hall of Echoes");
    let object = s.game().permanent_object(hall).unwrap();
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let clone = cast_clone_as(&mut s, ogre);
    let clone = permanent_of(&s, clone).unwrap();
    let wall = enter_battlefield(&mut s, "Rune-Sealed Wall");
    // Both activations go on the stack while Hall still has its printed ability.
    for target in [clone, wall] {
        activate(&mut s, hall, 0);
        assert!(s.choose_target(Target::Permanent(target)));
        pay_rest(&mut s);
    }
    settle(&mut s);
    let original = s.game();
    assert_eq!(original.characteristics(hall).name, "Gray Ogre");
    let (_, latest) = original.state.effects.copy_on(object).unwrap();
    let mut fork = original.clone();
    fork.state
        .effects
        .retain(|record| record.timestamp != latest);
    assert_eq!(fork.characteristics(hall).name, "Rune-Sealed Wall");
    assert_eq!(original.characteristics(hall).name, "Gray Ogre");
}

#[test]
fn hall_of_echoes_does_not_enter_when_it_copies_a_creature() {
    use crate::support::{
        game::enter_battlefield,
        inspect::{counters, hand, permanent_of},
        play::{activate, cast, settle},
    };
    use managym::state::target::Target;

    let mut s = auto_setup(&["Hall of Echoes", "Gray Ogre", "Prime Speaker Zegana"]);
    let hall = enter_battlefield(&mut s, "Hall of Echoes");
    let object = s.game().permanent_object(hall);
    enter_battlefield(&mut s, "Gray Ogre");
    let zegana = cast(&mut s, "Prime Speaker Zegana");
    settle(&mut s);
    let zegana = permanent_of(&s, zegana).unwrap();
    assert_eq!(counters(&s, zegana), 2);
    assert_eq!(hand(&s, 0).len(), 3);

    activate(&mut s, hall, 0);
    assert!(s.choose_target(Target::Permanent(zegana)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(hall).name, "Prime Speaker Zegana");
    assert_eq!(s.game().permanent_object(hall), object);
    assert_eq!(counters(&s, hall), 0);
    assert_eq!(hand(&s, 0).len(), 3);
}

#[test]
fn signed_power_controls_blocking_and_combat_assignment_uses_the_active_rule() {
    use crate::support::{
        game::{
            clear_summoning_sickness, enter_battlefield, five_color_unfunded_setup, move_to_hand,
        },
        inspect::permanent,
        play::{attack_with_group, cast_card, castable, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, target::Target},
    };

    for ghalta in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Ghalta the Immovable",
            "Loot, the Anomaly",
            "Tetsuko Umezawa, Fugitive",
            "Rune-Sealed Wall",
            "Bite Down",
        ]);
        let loot = enter_battlefield(&mut s, "Loot, the Anomaly");
        let wall = enter_battlefield(&mut s, "Rune-Sealed Wall");
        enter_battlefield(&mut s, "Tetsuko Umezawa, Fugitive");
        settle(&mut s);
        if ghalta {
            let spell = move_to_hand(&mut s, "Ghalta the Immovable");
            s.set_player_mana_pool(0, "CCW");
            assert!(castable(&mut s, spell));
            cast_card(&mut s, spell);
            settle(&mut s);
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        }
        clear_summoning_sickness(&mut s, loot);
        clear_summoning_sickness(&mut s, wall);
        assert!(s
            .game()
            .characteristics(wall)
            .keywords
            .has(Keyword::Defender));
        assert_eq!(s.game().characteristics(loot).power, -2);
        assert!(s.game().cant_be_blocked(loot));

        let mut noncombat = s.clone();
        let victim = noncombat.force_permanent_on_battlefield(1, "Rune-Sealed Wall");
        let bite = move_to_hand(&mut noncombat, "Bite Down");
        noncombat.set_player_mana_pool(0, "CG");
        cast_card(&mut noncombat, bite);
        assert!(noncombat.choose_target(Target::Permanent(loot)));
        assert!(noncombat.choose_target(Target::Permanent(victim)));
        spend_colorless(&mut noncombat);
        settle(&mut noncombat);
        assert_eq!(permanent(&noncombat, victim).damage, 0);

        if ghalta {
            let mut loot_alone = s.clone();
            loot_alone.advance_to_active_step(0, StepKind::DeclareAttackers);
            let life = loot_alone.life(1);
            attack_with_group(&mut loot_alone, &[loot]);
            loot_alone.advance_to_active_step(0, StepKind::End);
            loot_alone.assert_life(1, life - 4);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let life = s.life(1);
        let attackers = [loot, wall];
        attack_with_group(&mut s, &attackers[..if ghalta { 2 } else { 1 }]);
        s.advance_to_active_step(0, StepKind::End);
        s.assert_life(1, life - if ghalta { 10 } else { 2 });
        assert_eq!(s.game().characteristics(loot).power, -2);
    }
}

#[test]
fn dark_matter_counts_complete_groups_of_seven() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::library_top,
        play::settle,
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Dark Matter Manipulator"]);
    let creature = enter_battlefield(&mut s, "Dark Matter Manipulator");
    settle(&mut s);
    for (count, power) in [(3, 1), (6, 1), (7, 3), (13, 3), (14, 5)] {
        let player = managym::state::game_object::PlayerId(0);
        while s.game().state.zones.size(ZoneType::Graveyard, player) < count {
            let card = library_top(&s, 0);
            s.game_mut().move_object(card, ZoneType::Graveyard);
        }
        assert_eq!(s.game().characteristics(creature).power, power);
    }
}

#[test]
fn fblthp_domain_unions_basic_land_types_and_search_uses_announced_x() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup, move_to_hand},
        inspect::{hand, library_card},
        play::{cast_card, choose_mode, resolve_top, select_card, settle},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&[
        "Fblthp, Knows the Way",
        "Forest",
        "Forest",
        "Island",
        "Plains",
        "Mountain",
    ]);
    enter_battlefield(&mut s, "Forest");
    enter_battlefield(&mut s, "Forest");
    enter_battlefield(&mut s, "Island");
    let spell = move_to_hand(&mut s, "Fblthp, Knows the Way");
    s.set_player_mana_pool(0, "GGCC");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 2);
    resolve_top(&mut s);
    let creature = s.battlefield_permanents_named(0, "Fblthp, Knows the Way")[0];
    assert_eq!(s.game().characteristics(creature).power, 2);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let plains = library_card(&s, 0, "Plains");
    select_card(&mut s, plains);
    let mountain = library_card(&s, 0, "Mountain");
    select_card(&mut s, mountain);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 2);
}

#[test]
fn draconic_visitor_replaces_characteristics_but_keeps_creation_instructions() {
    use crate::support::{
        game::{move_card, response_priority_setup},
        inspect::{card_of, tapped, zone_of},
        play::{activate, cast, choose_mode, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{card::Keyword, mana::Color, zone::ZoneType},
    };

    let mut s = response_priority_setup(&[
        "Draconic Visitor",
        "Doubling Season",
        "Long-Bodied Grey Dog",
        "Mimic Vat",
        "Solemn Simulacrum",
    ]);
    s.force_permanent_on_battlefield(0, "Draconic Visitor");
    let season = s.force_permanent_on_battlefield(0, "Doubling Season");
    for first in [0, 1] {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, "3");
        cast(&mut branch, "Long-Bodied Grey Dog");
        pass_until(&mut branch, ActionSpaceKind::Modal);
        assert_eq!(branch.action_space().actions.len(), 2);
        choose_mode(&mut branch, first);
        settle(&mut branch);
        assert!(branch
            .battlefield_permanents_named(0, "Treasure Token")
            .is_empty());
        let dragons = branch.battlefield_permanents_named(0, "Dragon Token");
        assert_eq!(dragons.len(), 2);
        for dragon in dragons {
            let view = branch.game().characteristics(dragon);
            assert_eq!(view.pt(), (5, 5));
            assert_eq!(view.colors, [Color::Red].into_iter().collect());
            assert!(view.types.is_creature() && !view.types.is_artifact());
            assert!(view.has_subtype("Dragon") && !view.has_subtype("Treasure"));
            assert!(view.keywords.has(Keyword::Flying));
            assert!(view.activated_abilities.is_empty());
            assert!(tapped(&branch, dragon));
        }
    }

    let season_card = card_of(&s, season);
    move_card(&mut s, season_card, ZoneType::Graveyard);
    let vat = s.force_permanent_on_battlefield(0, "Mimic Vat");
    let simulacrum = s.force_permanent_on_battlefield(1, "Solemn Simulacrum");
    let simulacrum_card = card_of(&s, simulacrum);
    move_card(&mut s, simulacrum_card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, simulacrum_card), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "3");
    activate(&mut s, vat, 0);
    settle(&mut s);
    let [dragon] = s.battlefield_permanents_named(0, "Dragon Token")[..] else {
        panic!("Mimic Vat makes a Dragon instead of a Simulacrum copy");
    };
    assert!(s
        .game()
        .characteristics(dragon)
        .keywords
        .has(Keyword::Haste));
    assert!(s
        .battlefield_permanents_named(0, "Solemn Simulacrum")
        .is_empty());
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Dragon Token").is_empty());
}

#[test]
fn draconic_visitor_checks_token_types_before_battlefield_layers() {
    use crate::support::{
        game::{layer_fixture, response_priority_setup},
        play::{cast, settle},
    };
    use managym::state::{
        card::{CardType, CardTypes, PrintedCharacteristics, StaticAbility, StaticScope},
        effect::Modification,
    };

    let mut s = response_priority_setup(&["Draconic Visitor", "Dragon Fodder", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Draconic Visitor");
    layer_fixture(
        &mut s,
        "Gray Ogre",
        PrintedCharacteristics {
            name: "Artifact type witness".into(),
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::continuous(
                StaticScope::all(CardPredicate::default()),
                None,
                vec![Modification::AddTypes(vec![CardType::Artifact])],
            )],
            ..Default::default()
        },
    );
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Dragon Fodder");
    settle(&mut s);
    let goblins = s.battlefield_permanents_named(0, "Goblin Token");
    assert_eq!(goblins.len(), 2);
    assert!(goblins
        .into_iter()
        .all(|goblin| s.game().characteristics(goblin).types.is_artifact()));
    assert!(s.battlefield_permanents_named(0, "Dragon Token").is_empty());
}

#[test]
fn karn_suppresses_simultaneous_creature_entry_triggers() {
    use crate::support::{
        game::{plant_in_graveyard, response_priority_setup},
        inspect::{counters_of, library, tapped},
        play::{cast, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = response_priority_setup(&[
        "Karn, Argent Defender",
        "Dark Matter Manipulator",
        "Mossborn Hydra",
        "Elixir",
        "Impact Tremors",
        "Return to the Light Realms",
    ]);
    s.force_permanent_on_battlefield(0, "Impact Tremors");
    for name in ["Dark Matter Manipulator", "Mossborn Hydra", "Elixir"] {
        plant_in_graveyard(&mut s, 0, name);
    }
    for with_karn in [false, true] {
        let mut branch = s.clone();
        if with_karn {
            plant_in_graveyard(&mut branch, 0, "Karn, Argent Defender");
        }
        branch.set_player_mana_pool(0, "7WW");
        cast(&mut branch, "Return to the Light Realms");
        let before_library = library(&branch, 0).len();
        let before_life = branch.life(1);
        settle(&mut branch);
        assert_eq!(
            branch
                .battlefield_permanents_named(0, "Karn, Argent Defender")
                .len(),
            usize::from(with_karn)
        );
        let hydra = branch.battlefield_permanents_named(0, "Mossborn Hydra")[0];
        let elixir = branch.battlefield_permanents_named(0, "Elixir")[0];
        assert_eq!(counters_of(&branch, hydra, CounterKind::PlusOnePlusOne), 1);
        assert!(tapped(&branch, elixir));
        assert_eq!(
            library(&branch, 0).len(),
            before_library - if with_karn { 0 } else { 3 }
        );
        assert_eq!(branch.life(1), before_life - if with_karn { 0 } else { 2 });
    }
}

#[test]
fn karn_suppresses_landfall_only_for_artifact_or_creature_lands() {
    use crate::support::{
        game::response_priority_setup, inspect::permanent_of, play::enter_and_settle,
    };

    let mut s = response_priority_setup(&[
        "Karn, Argent Defender",
        "Tireless Tracker",
        "Dryad Arbor",
        "Toph, the First Metalbender",
        "Elixir",
    ]);
    for name in ["Tireless Tracker", "Toph, the First Metalbender"] {
        s.force_permanent_on_battlefield(0, name);
    }
    for with_karn in [false, true] {
        let mut branch = s.clone();
        if with_karn {
            branch.force_permanent_on_battlefield(0, "Karn, Argent Defender");
        }
        for (i, name) in ["Dryad Arbor", "Elixir", "Forest"].into_iter().enumerate() {
            let object = enter_and_settle(&mut branch, name);
            let view = branch
                .game()
                .characteristics(permanent_of(&branch, object).unwrap());
            assert!(view.types.is_land());
            assert_eq!(view.types.is_artifact(), name == "Elixir");
            assert_eq!(view.types.is_creature(), name == "Dryad Arbor");
            assert_eq!(
                branch.battlefield_permanents_named(0, "Clue Token").len(),
                if with_karn {
                    usize::from(name == "Forest")
                } else {
                    i + 1
                },
                "{name}, Karn present: {with_karn}"
            );
        }
    }
}

#[test]
fn karn_checks_enchantment_entry_after_continuous_animation() {
    use crate::support::{
        game::{layer_fixture, response_priority_setup},
        inspect::{card_of, permanent_of, zone_of},
        play::{cast, settle},
    };
    use managym::state::{
        card::{CardType, CardTypes, PrintedCharacteristics, StaticAbility, StaticScope},
        effect::Modification,
        zone::ZoneType,
    };

    let mut s = response_priority_setup(&["Karn, Argent Defender", "Memory Trap", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Karn, Argent Defender");
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let target_card = card_of(&s, target);
    for animated in [false, true] {
        let mut branch = s.clone();
        if animated {
            // Model the relevant part of Opalescence without adding the card.
            layer_fixture(
                &mut branch,
                "Gray Ogre",
                PrintedCharacteristics {
                    name: "Enchantment animation witness".into(),
                    types: CardTypes::new([CardType::Enchantment]),
                    statics: vec![StaticAbility::continuous(
                        StaticScope::other(
                            CardPredicate::card_type(CardType::Enchantment)
                                .and_not(CardPredicate::subtype("Aura")),
                        ),
                        None,
                        vec![
                            Modification::BecomeCreature,
                            Modification::SetBasePt {
                                power: Some(3.into()),
                                toughness: Some(3.into()),
                            },
                        ],
                    )],
                    ..Default::default()
                },
            );
        }
        branch.set_player_mana_pool(0, "2W");
        let trap = cast(&mut branch, "Memory Trap");
        settle(&mut branch);
        let view = branch
            .game()
            .characteristics(permanent_of(&branch, trap).unwrap());
        assert!(view.types.is_enchantment());
        assert_eq!(view.types.is_creature(), animated);
        assert_eq!(
            zone_of(&branch, target_card),
            Some(if animated {
                ZoneType::Battlefield
            } else {
                ZoneType::Exile
            })
        );
    }
}

#[test]
fn wordsmith_reads_actual_noncombat_damage_and_arena_can_prepare_it_again() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::find_owned_card_off_battlefield,
        play::{activate, attack_with, cast_card, offers_ability, settle},
    };
    use managym::state::{
        card::Keyword,
        game_object::{PlayerId, Target},
    };
    let mut s = five_color_setup(&["Whiplash Wordsmith", "Hexhaven Dueling Arena"]);
    let smith = enter_battlefield(&mut s, "Whiplash Wordsmith");
    let arena = enter_battlefield(&mut s, "Hexhaven Dueling Arena");
    assert!(!s.game().characteristics(smith).keywords.has(Keyword::Haste));
    let verse = find_owned_card_off_battlefield(&s, 0, "Vicious Verse");
    s.set_player_mana_pool(0, "B");
    cast_card(&mut s, verse);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    settle(&mut s);
    let view = s.game().characteristics(smith);
    assert!(view.keywords.has(Keyword::Flying) && view.keywords.has(Keyword::Haste));
    s.set_player_mana_pool(0, "CCCC");
    assert!(!offers_ability(&mut s, arena, 0));
    let mut after_combat = s.clone();
    activate(&mut s, arena, 1);
    assert!(s.choose_target(Target::Permanent(smith)));
    settle(&mut s);
    let again = find_owned_card_off_battlefield(&s, 0, "Vicious Verse");
    assert_ne!(again, verse);

    use managym::flow::turn::StepKind;
    after_combat.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut after_combat, smith);
    after_combat.advance_to_active_step(0, StepKind::PostcombatMain);
    after_combat.set_player_mana_pool(0, "CC");
    assert!(offers_ability(&mut after_combat, arena, 0));
    activate(&mut after_combat, arena, 0);
    assert!(after_combat.choose_target(Target::Permanent(smith)));
    settle(&mut after_combat);
    assert_ne!(
        find_owned_card_off_battlefield(&after_combat, 0, "Vicious Verse"),
        verse
    );
    after_combat.advance_to_active_step(1, StepKind::Main);
    assert!(!after_combat
        .game()
        .characteristics(smith)
        .keywords
        .has(Keyword::Flying));
}

#[test]
fn bloodline_recollector_prepares_after_three_creature_deaths() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, find_owned_card_off_battlefield},
        play::{cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            stack_object::StackObject,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Bloodline Recollector", "Gray Ogre"]);
    let recollector = enter_battlefield(&mut s, "Bloodline Recollector");
    let source = card_of(&s, recollector);
    let resolve_after_deaths = |s: &mut Scenario, active| {
        for player in [0, 1, 1] {
            let dead = s.force_permanent_on_battlefield(player, "Gray Ogre");
            let object = s.game().permanent_object(dead).unwrap();
            s.game_mut().move_object(object, ZoneType::Graveyard);
        }
        s.advance_to_active_step(active, StepKind::End);
        assert!(matches!(
            s.game().state.stack_objects.as_slice(),
            [ability @ StackObject::TriggeredAbility(_)] if ability.source_object() == source
        ));
        settle(s);
    };
    s.assert_zone_size(0, ZoneType::Exile, 0);
    resolve_after_deaths(&mut s, 0);
    let craving = find_owned_card_off_battlefield(&s, 0, "Ancestral Craving");
    s.assert_zone_size(0, ZoneType::Exile, 1);

    s.advance_to_active_step(1, StepKind::Main);
    resolve_after_deaths(&mut s, 1);
    s.assert_zone_size(0, ZoneType::Exile, 1);
    assert_eq!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))[0],
        craving,
        "the second trigger leaves the original copy alone"
    );
    s.advance_to_active_step(0, StepKind::Main);
    let life = s.life(1);
    let cards = crate::support::inspect::hand(&s, 1).len();
    s.set_player_mana_pool(0, "B");
    cast_card(&mut s, craving);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), life - 3);
    assert_eq!(crate::support::inspect::hand(&s, 1).len(), cards + 3);
}

#[test]
fn recursive_recruitment_counts_graveyard_cards_after_flashback_announcement() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{counters_of, library_top, now},
        play::{cast_card, pay_rest, settle},
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_setup(&["Recursive Recruitment"]);
    let spell = move_to_hand(&mut s, "Recursive Recruitment");
    for _ in 0..5 {
        let filler = library_top(&s, 0);
        s.game_mut().move_object(filler, ZoneType::Graveyard);
    }
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    settle(&mut s);
    let normal = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(normal.len(), 2);
    let flashback = now(&s, spell);
    s.set_player_mana_pool(0, "UUUUBBBBCCCCCC");
    cast_card(&mut s, flashback);
    pay_rest(&mut s);
    settle(&mut s);
    let all = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(all.len(), 4);
    for id in all {
        assert_eq!(
            counters_of(&s, id, CounterKind::PlusOnePlusOne),
            i32::from(!normal.contains(&id))
        );
    }
    assert_eq!(
        s.game().state.zones.zone_of(now(&s, spell)),
        Some(ZoneType::Exile)
    );
}

#[test]
fn theoretical_necromancer_exiles_itself_and_recovers_another_card() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{offered_targets, zone_of},
        play::{activate_card, settle, spend_colorless},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Theoretical Necromancer", "Gray Ogre"]);
    let necromancer = plant_in_graveyard(&mut s, 0, "Theoretical Necromancer");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    activate_card(&mut s, necromancer, 0);
    assert_eq!(offered_targets(&s), [Target::GraveyardCard(ogre)]);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, necromancer), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
}

#[test]
fn ajanis_anguish_uses_cast_x_and_grants_trample_only_to_its_team() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::keywords,
        play::{cast_card, choose_mode, resolve_top, settle},
    };
    use managym::state::{card::Keyword, game_object::PlayerId, target::Target};

    let mut s = five_color_unfunded_setup(&["Ajani's Anguish", "Gray Ogre"]);
    let friendly = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Ajani's Anguish");
    s.set_player_mana_pool(0, "RCCC");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 3);
    let life = s.life(1);
    resolve_top(&mut s);
    assert!(keywords(&s, friendly).has(Keyword::Trample));
    assert!(!keywords(&s, enemy).has(Keyword::Trample));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, life - 3);
}

#[test]
fn stingcaster_flashback_is_exact_expires_and_exiles_the_cast_spell() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, plant_in_graveyard},
        inspect::{offered_targets_with_aliases, top_spell, zone_of},
        play::{cast_card, castable, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, mana::Color, target::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Stingcaster Mage", "Lightning Bolt", "Diviner of Victory"]);
    let first = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let other = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let diviner = plant_in_graveyard(&mut s, 0, "Diviner of Victory");
    let card = &s.game().state[diviner];
    assert_eq!(card.name, "Diviner of Victory");
    assert!(card.types.is_creature());
    assert_eq!(card.color_bits(), Color::Blue.bit());
    assert_eq!(card.mana_value_with_x(0), 1);

    enter_battlefield(&mut s, "Stingcaster Mage");
    s.pass_priority();
    let targets = offered_targets_with_aliases(&s);
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&Target::GraveyardCard(first)));
    assert!(targets.contains(&Target::GraveyardCard(other)));
    assert!(s.choose_target(Target::GraveyardCard(first)));
    settle(&mut s);
    assert!(castable(&mut s, first));
    assert!(!castable(&mut s, other));
    let mut expired = s.clone();
    expired.advance_to_active_step(1, StepKind::Main);
    expired.advance_to_active_step(0, StepKind::Main);
    expired.set_player_mana_pool(0, "R");
    assert!(!castable(&mut expired, first));
    cast_card(&mut s, first);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!((top_spell(&s).leave_stack == LeaveStack::Exile));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
}

#[test]
fn sphinxs_approach_needs_all_four_copies_and_exiles_the_resolving_spell() {
    use crate::support::{
        game::{clear_hand, move_to_hand, plant_in_graveyard, Scenario},
        inspect::{library_card, offered_cards, offered_cards_with_aliases, zone_of},
        play::{cast_card, resolve_top, select_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        format::{
            constructed::Constructed,
            limited::{CardPool, Limited},
        },
        state::{deck::Deck, zone::ZoneType},
    };
    let name = "Sphinx's Approach";
    let library: std::collections::BTreeMap<String, usize> = [
        (name.to_owned(), 10),
        ("Island".into(), 48),
        ("Sphinx of Forgotten Lore".into(), 2),
    ]
    .into();
    let format = Constructed::new(
        &[name.to_owned(), "Sphinx of Forgotten Lore".into()],
        60,
        4,
        Some(15),
        &[],
        true,
    )
    .unwrap();
    assert_eq!(
        format.issues(&Deck::new(library.clone(), Default::default())),
        []
    );
    let limited = Limited::new(&[name.to_owned()]).unwrap();
    let pool = CardPool::new([(name.to_owned(), 5)].into()).unwrap();
    for count in [5, 6] {
        let deck = [(name.to_owned(), count), ("Island".into(), 35)].into();
        let issues = limited.issues(&deck, Some(&pool)).unwrap();
        if count == 5 {
            assert!(issues.is_empty());
        } else {
            assert_eq!(issues.len(), 1);
            assert_eq!(issues[0].code, "pool_count");
            assert_eq!(issues[0].card_name.as_deref(), Some(name));
        }
    }
    for count in [3, 5] {
        let mut s = Scenario::new(library.clone(), [("Forest".into(), 60)].into(), 161);
        s.advance_to_active_step(0, StepKind::Main);
        clear_hand(&mut s, 0);
        let copies: Vec<_> = (0..count)
            .map(|_| plant_in_graveyard(&mut s, 0, name))
            .collect();
        let spell = move_to_hand(&mut s, name);
        s.set_player_mana_pool(0, "UUC");
        cast_card(&mut s, spell);
        resolve_top(&mut s);
        s.assert_zone_size(0, ZoneType::Hand, 2);
        if count == 3 {
            assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
            s.assert_zone_size(0, ZoneType::Exile, 0);
            continue;
        }
        assert_eq!(offered_cards_with_aliases(&s).len(), 5);
        for index in 0..4 {
            let choice = offered_cards(&s)[0];
            select_card(&mut s, choice);
            if index < 3 {
                assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
                s.assert_zone_size(0, ZoneType::Exile, 0);
            }
        }
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
        assert_eq!(
            copies
                .iter()
                .filter(|&&copy| zone_of(&s, copy) == Some(ZoneType::Graveyard))
                .count(),
            1
        );
        s.assert_zone_size(0, ZoneType::Exile, 5);
        let sphinx = library_card(&s, 0, "Sphinx of Forgotten Lore");
        select_card(&mut s, sphinx);
        settle(&mut s);
        assert_eq!(zone_of(&s, sphinx), Some(ZoneType::Battlefield));
    }
}

#[test]
fn tenured_tethermage_uses_two_distinct_untapped_artifacts_and_creates_tapped_heartwoods() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, counters, offered_cards, tapped, zone_of},
        play::{activate, resolve_top, select_card, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Tenured Tethermage", "Traxos, Academy Guardian", "Sol Ring"]);
    let first = enter_battlefield(&mut s, "Traxos, Academy Guardian");
    let second = enter_battlefield(&mut s, "Sol Ring");
    let land = enter_battlefield(&mut s, "Forest");
    let land = card_of(&s, land);
    let mage = enter_battlefield(&mut s, "Tenured Tethermage");
    s.pass_priority();
    resolve_top(&mut s);
    select_card(&mut s, land);
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    let heartwoods = s.battlefield_permanents_named(0, "Heartwood Token");
    assert_eq!(heartwoods.len(), 2);
    assert!(heartwoods.into_iter().all(|id| tapped(&s, id)));
    let first_object = card_of(&s, first);
    let second_object = card_of(&s, second);
    activate(&mut s, mage, 0);
    assert!(offered_cards(&s).contains(&first_object));
    select_card(&mut s, first_object);
    if offered_cards(&s).contains(&second_object) {
        select_card(&mut s, second_object);
    }
    assert!(tapped(&s, first) && tapped(&s, second));
    settle(&mut s);
    assert_eq!(counters(&s, mage), 2);
}

#[test]
fn echoverse_fulcrum_loots_then_exiles_as_the_cost_of_a_creature_sweeper() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, hand, zone_of},
        play::{activate, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["The Echoverse Fulcrum", "Gray Ogre"]);
    let creature = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let creature = card_of(&s, creature);
    let fulcrum = enter_battlefield(&mut s, "The Echoverse Fulcrum");
    let object = card_of(&s, fulcrum);
    s.pass_priority();
    settle(&mut s);
    assert!(hand(&s, 0).is_empty());
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
    activate(&mut s, fulcrum, 0);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, creature), Some(ZoneType::Battlefield));
    settle(&mut s);
    assert_eq!(zone_of(&s, creature), Some(ZoneType::Graveyard));
}

#[test]
fn traxos_uses_the_noncreature_cast_history_and_triggers_prowess() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{keywords, permanent_named},
        play::{cast_card, castable, settle},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_unfunded_setup(&["Traxos, Academy Guardian", "Sol Ring"]);
    let traxos = move_to_hand(&mut s, "Traxos, Academy Guardian");
    let ring = move_to_hand(&mut s, "Sol Ring");
    s.set_player_mana_pool(0, "UCC");
    assert!(!castable(&mut s, traxos));
    cast_card(&mut s, ring);
    settle(&mut s);
    s.set_player_mana_pool(0, "UC");
    assert!(castable(&mut s, traxos));
    cast_card(&mut s, traxos);
    settle(&mut s);
    let traxos = permanent_named(&s, "Traxos, Academy Guardian");
    assert!(keywords(&s, traxos).has(Keyword::Flying));
    assert!(keywords(&s, traxos).has(Keyword::Vigilance));
    let ring = move_to_hand(&mut s, "Sol Ring");
    s.set_player_mana_pool(0, "C");
    cast_card(&mut s, ring);
    settle(&mut s);
    assert_eq!(s.game().characteristics(traxos).power, 2);
}

#[test]
fn marwyn_sacrifices_one_artifact_or_land_and_draws_after_payment() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, five_color_setup, until_end_of_turn},
        inspect::{card_of, hand, offered_cards, tapped, zone_of},
        play::{activate, select_card, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Marwyn, the Clearcutter", "Sol Ring"]);
    let marwyn = enter_battlefield(&mut s, "Marwyn, the Clearcutter");
    clear_summoning_sickness(&mut s, marwyn);
    let land = enter_battlefield(&mut s, "Forest");
    use managym::state::{card::CardType, effect::Modification};
    until_end_of_turn(
        &mut s,
        land,
        Modification::AddTypes(vec![CardType::Artifact]),
    );
    let land = card_of(&s, land);
    let artifact = enter_battlefield(&mut s, "Sol Ring");
    let artifact = card_of(&s, artifact);
    activate(&mut s, marwyn, 0);
    spend_colorless(&mut s);
    let choices = offered_cards(&s);
    assert_eq!(choices.len(), 2);
    assert!(choices.contains(&land) && choices.contains(&artifact));
    select_card(&mut s, land);
    spend_colorless(&mut s);
    assert!(tapped(&s, marwyn));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, artifact), Some(ZoneType::Battlefield));
    assert!(hand(&s, 0).is_empty());
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn winter_convokes_with_a_summoning_sick_creature() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{card_of, permanent, tapped, top_spell},
        play::{cast_card, choose, pay_rest, settle},
    };
    use managym::{
        agent::action::Action,
        state::payment::{How, Toward},
    };

    let mut s = five_color_unfunded_setup(&["Winter, Team Player", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(permanent(&s, ogre).summoning_sick);
    let winter = move_to_hand(&mut s, "Winter, Team Player");
    s.set_player_mana_pool(0, "CCCC");
    cast_card(&mut s, winter);
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == ogre),
    );
    pay_rest(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(
        top_spell(&s)
            .spent
            .contributed(How::Tapped, Toward::Convoke)
            .collect::<Vec<_>>(),
        [card_of(&s, ogre)]
    );
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Winter, Team Player")
            .len(),
        1
    );
}

#[test]
fn winter_trigger_resolves_before_its_spell_and_survives_a_counter() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_to_hand},
        inspect::{now, zone_of},
        play::{cast_card, choose_mode, resolve_top, settle},
    };
    use managym::state::{game_object::Target, stack_object::StackObject, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Winter, Team Player",
        "Gray Ogre",
        "Sol Ring",
        "Counterspell",
        "Fatehold Charm",
    ]);
    s.force_permanent_on_battlefield(0, "Winter, Team Player");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    let charm = force_new_card_in_hand(&mut s, 1, "Fatehold Charm");
    let ring = move_to_hand(&mut s, "Sol Ring");
    s.set_player_mana_pool(0, "C");
    s.set_player_mana_pool(1, "WUU");
    cast_card(&mut s, ring);
    assert_eq!(s.game().characteristics(ogre).power, 2);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
    ));

    let mut ordinary = s.clone();
    resolve_top(&mut ordinary);
    assert_eq!(ordinary.game().characteristics(ogre).power, 3);
    assert_eq!(zone_of(&ordinary, ring), Some(ZoneType::Stack));
    settle(&mut ordinary);
    assert_eq!(zone_of(&ordinary, ring), Some(ZoneType::Battlefield));

    s.pass_priority();
    for (response, destination) in [(counter, ZoneType::Graveyard), (charm, ZoneType::Hand)] {
        let mut branch = s.clone();
        cast_card(&mut branch, response);
        if response == charm {
            choose_mode(&mut branch, 1);
        }
        assert!(branch.choose_target(Target::StackSpell(now(&branch, ring))));
        resolve_top(&mut branch);
        assert_eq!(zone_of(&branch, ring), Some(destination));
        assert_eq!(branch.game().characteristics(ogre).power, 2);
        settle(&mut branch);
        assert_eq!(branch.game().characteristics(ogre).power, 3);
    }
}

#[test]
fn winter_convokes_the_modified_alternative_cost_without_changing_mana_value() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{card_of, top_spell},
        play::{cast_card, castable, choose, pay_rest},
    };
    use managym::{
        agent::action::Action,
        flow::cast_permission::PlayGrant,
        state::{
            card::AdditionalCost,
            game_object::PlayerId,
            mana::ManaCost,
            payment::{How, Toward},
            permission::{PlayCost, PlayDuration, PlayTerms},
            zone::ZoneType,
        },
    };

    let name = "Winter, Team Player";
    let mut s =
        five_color_unfunded_setup(&[name, "Runeclaw Bear", "Gray Ogre", "Heartless Summoning"]);
    let green = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let generic = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Heartless Summoning");
    let winter = move_from_library(&mut s, 0, name, ZoneType::Exile);
    // {3}{G} alternative + {1} additional + {3} tax - {2} reduction = {5}{G}.
    let card = &mut s.game_mut().state[winter];
    card.additional_costs
        .push(AdditionalCost::Pay(PaymentCost::Mana(ManaCost::parse(
            "{1}",
        ))));
    card.statics
        .push(CostModification::increase(CostSubject::This, 3).into());
    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        winter,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms {
            cost: PlayCost::Mana(ManaCost::parse("{3}{G}")),
            ..Default::default()
        },
    ));

    s.set_player_mana_pool(0, "3");
    assert!(!castable(&mut s, winter));
    s.set_player_mana_pool(0, "4");
    cast_card(&mut s, winter);
    for convoker in [green, generic] {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == convoker),
        );
    }
    pay_rest(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 4);
    assert_eq!(
        spell
            .spent
            .contributed(How::Tapped, Toward::Convoke)
            .collect::<Vec<_>>(),
        [green, generic].map(|id| card_of(&s, id))
    );
    let object = &s.game().state[spell.object];
    assert_eq!(object.mana_cost, Some(ManaCost::parse("{4}{R}")));
    assert_eq!(object.mana_value_with_x(spell.x), 5);
}

#[test]
fn winter_cannot_convoke_with_creatures_tapped_or_sacrificed_for_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{card_of, has_action, tapped, top_spell, zone_of},
        play::{activate, cast_card, choose, choose_mode, pay_rest, select_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            payment::{How, Toward},
            zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&[
        "Winter, Team Player",
        "Bolg's Company",
        "Raging Goblin",
        "Gray Ogre",
    ]);
    let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
    let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sacrifice = card_of(&s, goblin);
    let winter = move_to_hand(&mut s, "Winter, Team Player");
    s.set_player_mana_pool(0, "2");
    cast_card(&mut s, winter);
    let is_convoke =
        |a: &Action, id| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == id);
    for id in [company, goblin, ogre] {
        assert!(has_action(&s, |a| is_convoke(a, id)));
    }
    activate(&mut s, company, 0);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, sacrifice);
    }
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    assert!(tapped(&s, company));
    assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
    for id in [company, goblin] {
        assert!(!has_action(&s, |a| is_convoke(a, id)));
    }
    choose(&mut s, |a| is_convoke(a, ogre));
    pay_rest(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 4);
    assert_eq!(
        spell
            .spent
            .contributed(How::Tapped, Toward::Convoke)
            .collect::<Vec<_>>(),
        [card_of(&s, ogre)]
    );
}

#[test]
fn winter_can_convoke_without_removing_its_attacker_or_blocker_from_combat() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, move_to_hand},
        inspect::{card_of, tapped, zone_of},
        play::{attack_with, cast_card, choose, pay_rest, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::zone::ZoneType,
    };

    for active in [0, 1] {
        let mut s = five_color_unfunded_setup(&[
            "Winter, Team Player",
            "Radagast of Rhosgobel",
            "Serra Angel",
            "Gray Ogre",
        ]);
        s.game_mut().skip_trivial = false;
        s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
        let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        for creature in [angel, ogre] {
            clear_summoning_sickness(&mut s, creature);
        }
        let winter = move_to_hand(&mut s, "Winter, Team Player");
        s.advance_to_active_step(active, StepKind::DeclareAttackers);
        attack_with(&mut s, if active == 0 { angel } else { ogre });
        if active == 1 {
            s.advance_to_step(StepKind::DeclareBlockers);
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(id), .. } if *blocker == angel && *id == ogre),
            );
            while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
                s.decline_block();
            }
            s.pass_priority();
        }
        assert!(!tapped(&s, angel));
        s.set_player_mana_pool(0, "1R");
        cast_card(&mut s, winter);
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == angel),
        );
        pay_rest(&mut s);
        assert!(tapped(&s, angel));
        settle(&mut s);

        s.advance_to_step(StepKind::EndOfCombat);
        if active == 0 {
            s.assert_life(1, 16);
        } else {
            assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
            s.assert_life(0, 20);
        }
    }
}

#[test]
fn ghalta_the_unstoppable_reduces_cost_by_greatest_signed_power_and_grants_trample() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::keywords,
        play::{cast_card, castable, settle},
    };
    use managym::state::card::Keyword;
    let mut s =
        five_color_unfunded_setup(&["Loot, the Anomaly", "Gray Ogre", "Ghalta the Unstoppable"]);
    let loot = s.force_permanent_on_battlefield(0, "Loot, the Anomaly");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ghalta = move_to_hand(&mut s, "Ghalta the Unstoppable");
    s.set_player_mana_pool(0, "GCCCCC");
    assert!(!castable(&mut s, ghalta));
    s.set_player_mana_pool(0, "GCCCCCC");
    assert!(castable(&mut s, ghalta));
    cast_card(&mut s, ghalta);
    settle(&mut s);
    assert!(keywords(&s, loot).has(Keyword::Trample));
    assert_eq!(s.game().characteristics(loot).power, -2);
}

#[test]
fn ghalta_prices_after_leaving_the_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::top_spell,
        play::{cast_card, castable, spend_colorless},
    };

    for (name, short, exact) in [
        ("Ghalta the Immovable", "5W", "6W"),
        ("Ghalta the Unstoppable", "5G", "6G"),
    ] {
        let mut s = five_color_unfunded_setup(&[name, "Maro"]);
        let spell = move_to_hand(&mut s, name);
        move_to_hand(&mut s, "Island");
        move_to_hand(&mut s, "Swamp");
        let maro = s.force_permanent_on_battlefield(0, "Maro");
        assert_eq!(s.game().characteristics(maro).pt(), (3, 3));

        s.set_player_mana_pool(0, short);
        assert!(!castable(&mut s, spell), "Maro will be 2/2 on announcement");
        s.set_player_mana_pool(0, exact);
        cast_card(&mut s, spell);
        assert_eq!(s.game().characteristics(maro).pt(), (2, 2));
        spend_colorless(&mut s);
        assert_eq!(top_spell(&s).spent.total(), 7);
    }
}

#[test]
fn ghalta_keeps_the_locked_cost_and_opens_responses_only_after_payment() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_to_hand, set_counters},
        inspect::{can_cast, card_of, top_spell, zone_of},
        play::{activate, cast_card, castable, choose_mode, pay_rest, select_card},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, permanent::CounterKind, zone::ZoneType},
    };

    for (name, pip) in [
        ("Ghalta the Immovable", "W"),
        ("Ghalta the Unstoppable", "G"),
    ] {
        let mut s =
            five_color_unfunded_setup(&[name, "Bolg's Company", "Raging Goblin", "Lightning Bolt"]);
        let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
        let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
        let sacrifice = card_of(&s, goblin);
        set_counters(&mut s, goblin, CounterKind::PlusOnePlusOne, 5);
        let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        s.set_player_mana_pool(1, "R");
        let spell = move_to_hand(&mut s, name);
        s.set_player_mana_pool(0, pip);

        cast_card(&mut s, spell);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(!can_cast(&s, bolt));
        activate(&mut s, company, 0);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            select_card(&mut s, sacrifice);
        }
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        }
        pay_rest(&mut s);
        assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
        assert_eq!(s.game().characteristics(company).pt(), (2, 2));
        let cast = top_spell(&s);
        assert_eq!(cast.spent.total(), 3, "the sacrificed 6/6 set the cost");
        assert_eq!(s.game().state[cast.object].mana_value_with_x(cast.x), 9);
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert!(can_cast(&s, bolt));

        let mut s = five_color_unfunded_setup(&[name, "Bolg's Company"]);
        let creature = s.force_permanent_on_battlefield(0, "Bolg's Company");
        set_counters(&mut s, creature, CounterKind::PlusOnePlusOne, 7);
        let spell = move_to_hand(&mut s, name);
        s.set_player_mana_pool(0, "9C");
        assert!(
            !castable(&mut s, spell),
            "generic reduction can't pay the colored pip"
        );
        s.set_player_mana_pool(0, pip);
        cast_card(&mut s, spell);
        let cast = top_spell(&s);
        assert_eq!(cast.spent.total(), 1);
        assert_eq!(s.game().state[cast.object].mana_value_with_x(cast.x), 9);
    }
}

#[test]
fn tether_technician_targets_only_after_the_optional_discard() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand},
        inspect::{offered_cards, offered_targets, zone_of},
        play::{choose, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::PlayerId, target::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Tether Technician"]);
    let discard = move_to_hand(&mut s, "Forest");
    enter_battlefield(&mut s, "Tether Technician");
    assert!(offered_targets(&s).is_empty());
    s.pass_priority();
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), [discard]);
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert!(declined.game().state.stack_objects.is_empty());
    select_card(&mut s, discard);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let life = s.life(1);
    settle(&mut s);
    s.assert_life(1, life - 2);
}

#[test]
fn hungering_puppetbeast_pays_another_artifact_then_chooses_a_keyword() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{card_of, counters, keywords, offered_cards},
        play::{activate, choose_mode, resolve_top, select_card, settle, spend_colorless},
    };
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Hungering Puppetbeast"]);
    let beast = enter_battlefield(&mut s, "Hungering Puppetbeast");
    s.pass_priority();
    settle(&mut s);
    let heartwood = s.battlefield_permanents_named(0, "Heartwood Token")[0];
    let heartwood = card_of(&s, heartwood);
    activate(&mut s, beast, 0);
    spend_colorless(&mut s);
    assert_eq!(offered_cards(&s), [heartwood]);
    select_card(&mut s, heartwood);
    spend_colorless(&mut s);
    assert_eq!(counters(&s, beast), 0);
    resolve_top(&mut s);
    assert_eq!(counters(&s, beast), 1);
    choose_mode(&mut s, 1);
    assert!(keywords(&s, beast).has(Keyword::Hexproof));
    assert!(!keywords(&s, beast).has(Keyword::Haste));
    assert!(!keywords(&s, beast).has(Keyword::Trample));
}

#[test]
fn something_worth_saving_recovers_only_a_card_from_this_mill() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, plant_in_graveyard},
        inspect::{library, offered_cards, zone_of},
        play::{cast_card, resolve_top, select_card, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Something Worth Saving", "Gray Ogre"]);
    let prior = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Something Worth Saving");
    let milled = library(&s, 0);
    let milled = &milled[milled.len() - 4..];
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    let life = s.life(0);
    resolve_top(&mut s);
    let choices = offered_cards(&s);
    assert!(!choices.is_empty());
    assert!(choices
        .iter()
        .all(|c| milled.iter().any(|m| c.slot() == m.slot())));
    assert!(!choices.contains(&prior));
    select_card(&mut s, choices[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, choices[0]), Some(ZoneType::Hand));
    s.assert_life(0, life + 1);
}

#[test]
fn primal_witchstalker_targets_an_existing_graveyard_land_after_milling() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, plant_in_graveyard},
        inspect::{offered_targets, permanent_of, tapped},
        play::{resolve_top, settle},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Primal Witchstalker"]);
    let land = plant_in_graveyard(&mut s, 0, "Forest");
    enter_battlefield(&mut s, "Primal Witchstalker");
    assert!(offered_targets(&s).is_empty());
    s.pass_priority();
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 5);
    assert!(s.choose_target(Target::GraveyardCard(land)));
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, land).unwrap()));
}

#[test]
fn eye_of_jace_checks_threshold_after_surveil_and_deals_damage_after_sacrifice() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, plant_in_graveyard},
        inspect::{card_of, offered_cards, zone_of},
        play::{resolve_top, select_card, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Eye of Jace"]);
    let eye = enter_battlefield(&mut s, "Eye of Jace");
    let eye = card_of(&s, eye);
    for _ in 0..6 {
        plant_in_graveyard(&mut s, 0, "Forest");
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    let top = offered_cards(&s)[0];
    let life = s.life(0);
    let opponent_life = s.life(1);
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, eye), Some(ZoneType::Graveyard));
    s.assert_life(0, life + 2);
    s.assert_life(1, opponent_life - 2);
}

#[test]
fn room_of_refuge_remembers_its_entry_color_and_pays_its_sorcery_activation() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{card_of, counters, tapped, zone_of},
        play::{activate, choose, choose_entry_value, settle, tap_for_mana},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{mana::Mana, target::Target, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Room of Refuge", "Gray Ogre"]);
    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_to_hand(&mut s, "Room of Refuge");
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == card),
    );
    choose_entry_value(&mut s, "Red");
    let room = s.battlefield_permanents_named(0, "Room of Refuge")[0];
    assert!(tapped(&s, room));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.allow_priority_floats();
    tap_for_mana(&mut s, room);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("R"));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let room_object = card_of(&s, room);
    s.set_player_mana_pool(0, "CCCCC");
    activate(&mut s, room, 1);
    assert!(s.choose_target(Target::Permanent(creature)));
    assert_eq!(zone_of(&s, room_object), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(counters(&s, creature), 2);
}

#[test]
fn yuriko_chooses_an_entry_mode_and_counts_graveyard_on_resolution() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, pin_top, plant_in_graveyard},
        inspect::{keywords, library_top},
        play::{choose, choose_mode, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{card::Keyword, target::Target},
    };

    let mut s = five_color_setup(&["Yuriko, Hope from the Shadows", "Gray Ogre"]);
    let creature = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let yuriko = enter_battlefield(&mut s, "Yuriko, Hope from the Shadows");
    assert!(keywords(&s, yuriko).has(Keyword::Flash));
    s.pass_priority();
    let mut surveil = s.clone();
    let [top, next] = pin_top(&mut surveil, &["Mountain", "Forest"])[..] else {
        panic!("two library cards")
    };
    assert_eq!(library_top(&surveil, 0), top);
    choose_mode(&mut surveil, 1);
    resolve_top(&mut surveil);
    choose(&mut surveil, |a| matches!(a, Action::Decline { .. }));
    select_card(&mut surveil, next);
    select_card(&mut surveil, top);
    assert_eq!(library_top(&surveil, 0), next);

    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(creature)));
    plant_in_graveyard(&mut s, 0, "Forest");
    plant_in_graveyard(&mut s, 0, "Island");
    settle(&mut s);
    let view = s.game().characteristics(creature);
    assert_eq!((view.power, view.toughness), (0, 2));
}

#[test]
fn pia_searches_for_an_enchantment_only_after_discarding() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand},
        inspect::{library_card, offered_cards, zone_of},
        play::{choose, resolve_top, select_card, settle},
    };
    use managym::{agent::action::Action, state::zone::ZoneType};

    let mut s = five_color_setup(&["Pia, Aether Ascetic", "Doubling Season", "Gray Ogre"]);
    let discard = move_to_hand(&mut s, "Gray Ogre");
    let enchantment = library_card(&s, 0, "Doubling Season");
    enter_battlefield(&mut s, "Pia, Aether Ascetic");
    s.pass_priority();
    resolve_top(&mut s);
    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&declined, discard), Some(ZoneType::Hand));
    select_card(&mut s, discard);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert!(offered_cards(&s).contains(&enchantment));
    assert!(offered_cards(&s)
        .iter()
        .all(|&object| s.game().state[object].name == "Doubling Season"));
    select_card(&mut s, enchantment);
    settle(&mut s);
    assert_eq!(zone_of(&s, enchantment), Some(ZoneType::Hand));
}

#[test]
fn yoshimaru_and_doubling_season_can_order_a_creatures_entry_counters() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand},
        inspect::counters,
        play::{cast_card, choose_mode, resolve_top, settle, spend_colorless},
    };

    let mut results = Vec::new();
    for replacement in [0, 1] {
        let mut s = five_color_setup(&[
            "Yoshimaru, Beloved Companion",
            "Doubling Season",
            "Guiding Hydra",
        ]);
        enter_battlefield(&mut s, "Yoshimaru, Beloved Companion");
        enter_battlefield(&mut s, "Doubling Season");
        let hydra = move_to_hand(&mut s, "Guiding Hydra");
        cast_card(&mut s, hydra);
        choose_mode(&mut s, 2);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert_eq!(s.action_space().actions.len(), 2);
        choose_mode(&mut s, replacement);
        settle(&mut s);
        let hydra = s.battlefield_permanents_named(0, "Guiding Hydra")[0];
        results.push(counters(&s, hydra));
    }
    results.sort_unstable();
    assert_eq!(results, [5, 6]);
}

#[test]
fn tomik_adds_to_own_noncombat_damage_against_an_opponent_only() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, five_color_setup, move_to_hand},
        play::{attack_with, cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, target::Target},
    };

    for recipient in [0, 1] {
        let mut s = five_color_setup(&["Tomik, Izzet Sparkmage", "Lightning Bolt", "Gray Ogre"]);
        enter_battlefield(&mut s, "Tomik, Izzet Sparkmage");
        let attacker = enter_battlefield(&mut s, "Gray Ogre");
        clear_summoning_sickness(&mut s, attacker);
        let spell = move_to_hand(&mut s, "Lightning Bolt");
        let life = s.life(recipient);
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Player(PlayerId(recipient))));
        settle(&mut s);
        s.assert_life(recipient, life - 3 - i32::from(recipient == 1));
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let life = s.life(1);
        attack_with(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::End);
        s.assert_life(1, life - 2);
    }
}

#[test]
fn fblthp_wins_before_empty_draw_sba_and_shuffles_if_the_game_continues() {
    use crate::support::{
        game::{
            clear_summoning_sickness, enter_battlefield, five_color_setup, move_card, move_to_hand,
        },
        inspect::{card_of, library, zone_of},
        play::{attack_with_group, cast_card, resolve_top, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    for remaining in [1, 5] {
        let mut s = five_color_setup(&["Fblthp, Impossibly Lost", "Gray Ogre", "Opt"]);
        let fblthp = enter_battlefield(&mut s, "Fblthp, Impossibly Lost");
        let object = card_of(&s, fblthp);
        let first = enter_battlefield(&mut s, "Gray Ogre");
        let second = enter_battlefield(&mut s, "Gray Ogre");
        clear_summoning_sickness(&mut s, first);
        clear_summoning_sickness(&mut s, second);
        let opt = move_to_hand(&mut s, "Opt");
        for card in library(&s, 0).into_iter().skip(remaining) {
            s.game_mut().move_object(card, ZoneType::Graveyard);
        }
        if remaining == 1 {
            let mut outside_trigger = s.clone();
            let last = library(&outside_trigger, 0)[0];
            outside_trigger
                .game_mut()
                .move_object(last, ZoneType::Graveyard);
            cast_card(&mut outside_trigger, opt);
            settle(&mut outside_trigger);
            outside_trigger.assert_winner(1);
        }
        move_card(&mut s, opt, ZoneType::Graveyard);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[first, second]);
        s.advance_until(
            |s| !s.game().state.stack_objects.is_empty(),
            "combat damage trigger".into(),
        );
        assert_eq!(s.game().state.stack_objects.len(), 1);
        let mut absent = s.clone();
        if remaining == 5 {
            absent.game_mut().move_object(object, ZoneType::Graveyard);
            let before = absent.game().state.rng.get_word_pos();
            resolve_top(&mut absent);
            assert_eq!(zone_of(&absent, object), Some(ZoneType::Graveyard));
            absent.assert_zone_size(0, ZoneType::Library, 3);
            assert_ne!(absent.game().state.rng.get_word_pos(), before);
        }
        resolve_top(&mut s);
        if remaining == 1 {
            s.assert_winner(0);
        } else {
            assert_eq!(zone_of(&s, object), Some(ZoneType::Library));
            s.assert_zone_size(0, ZoneType::Library, 4);
            s.assert_zone_size(0, ZoneType::Hand, 2);
        }
    }
}

#[test]
fn hunters_axe_and_medics_kitesail_grant_distinct_attack_abilities() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, five_color_setup},
        inspect::keywords,
        play::{activate, attack_with, choose_mode, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, target::Target},
    };

    let mut s = five_color_setup(&["Hunter's Axe", "Medic's Kitesail", "Gray Ogre"]);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let axe = enter_battlefield(&mut s, "Hunter's Axe");
    let sail = enter_battlefield(&mut s, "Medic's Kitesail");
    for equipment in [axe, sail] {
        activate(&mut s, equipment, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
    }
    assert_eq!(s.game().characteristics(ogre).power, 5);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let life = s.life(0);
    attack_with(&mut s, ogre);
    s.advance_until(
        |s| {
            s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, managym::agent::action::Action::ChooseMode { .. }))
        },
        "the axe's resolving attack trigger".into(),
    );
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    s.assert_life(0, life + 1);
}

#[test]
fn puppet_crafting_animates_an_artifact_and_can_return_from_graveyard() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand, plant_in_graveyard},
        inspect::{offered_targets, zone_of},
        play::{activate_card, cast_card, settle, spend_colorless},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Puppet Crafting", "Sol Ring"]);
    let ring = enter_battlefield(&mut s, "Sol Ring");
    let spell = move_to_hand(&mut s, "Puppet Crafting");
    cast_card(&mut s, spell);
    assert_eq!(offered_targets(&s), [Target::Permanent(ring)]);
    assert!(s.choose_target(Target::Permanent(ring)));
    spend_colorless(&mut s);
    settle(&mut s);
    let view = s.game().characteristics(ring);
    assert!(view.types.is_artifact() && view.types.is_creature());
    assert!(view.subtypes.iter().any(|subtype| subtype == "Construct"));
    assert_eq!((view.power, view.toughness), (5, 5));
    let grave = plant_in_graveyard(&mut s, 0, "Puppet Crafting");
    activate_card(&mut s, grave, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, grave), Some(ZoneType::Hand));
}

#[test]
fn verdant_kraken_creates_a_forest_tentacle_on_both_upkeeps() {
    use crate::support::{
        game::{enter_battlefield, five_color_unfunded_setup},
        inspect::{card_of, has_action, tapped},
        play::{settle, tap_for_mana},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{
            game_object::PlayerId,
            mana::{Color, Mana},
        },
    };

    let mut s = five_color_unfunded_setup(&["Verdant Kraken"]);
    enter_battlefield(&mut s, "Verdant Kraken");
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    let tentacle = s.battlefield_permanents_named(0, "Forest Tentacle Token")[0];
    let view = s.game().characteristics(tentacle);
    assert!(view.types.is_land() && view.types.is_creature());
    assert!(view.has_subtype("Forest"));
    assert!(!s.game().state[card_of(&s, tentacle)]
        .supertypes
        .iter()
        .any(|kind| kind.eq_ignore_ascii_case("Basic")));
    assert!(view.colors.contains(&Color::Green));
    assert_eq!((view.power, view.toughness), (3, 3));
    if s.action_space().player != Some(PlayerId(0)) {
        s.pass_priority();
    }
    s.allow_priority_floats();
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == tentacle)
    ));
    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Forest Tentacle Token")
            .len(),
        2
    );
    tap_for_mana(&mut s, tentacle);
    assert!(tapped(&s, tentacle));
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("G"));
}

#[test]
fn split_second_preserves_a_cascade_trigger_and_blocks_its_nested_cast() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand, pin_top},
        inspect::{library, now, zone_of},
        play::{cast_card, resolve_top, select_card, settle, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{stack_object::StackObject, zone::ZoneType},
    };

    for split_second in [false, true] {
        let mut s =
            five_color_setup(&["Samut, Tyrant of Naktamun", "Volcanic Torrent", "Gray Ogre"]);
        if split_second {
            enter_battlefield(&mut s, "Samut, Tyrant of Naktamun");
        }
        let torrent = move_to_hand(&mut s, "Volcanic Torrent");
        let hit = pin_top(&mut s, &["Gray Ogre"])[0];
        cast_card(&mut s, torrent);
        spend_colorless(&mut s);
        assert!(matches!(s.game().state.stack_objects.as_slice(),
            [StackObject::Spell(spell), StackObject::TriggeredAbility(_)]
            if spell.object == now(&s, torrent)));
        resolve_top(&mut s);
        if split_second {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert!(matches!(
                s.game().state.stack_objects.as_slice(),
                [StackObject::Spell(_)]
            ));
            assert_eq!(library(&s, 0).first(), Some(&now(&s, hit)));
        } else {
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            select_card(&mut s, hit);
            assert_eq!(zone_of(&s, hit), Some(ZoneType::Stack));
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, torrent), Some(ZoneType::Graveyard));
    }
}

#[test]
fn tomik_and_a_damage_doubler_offer_both_replacement_orders() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_to_hand},
        play::{cast_card, choose_mode, resolve_top, settle},
    };
    use managym::state::{game_object::PlayerId, target::Target};

    let mut results = Vec::new();
    for first in [0, 1] {
        let mut s = five_color_setup(&[
            "Tomik, Izzet Sparkmage",
            "Twinflame Tyrant",
            "Lightning Bolt",
        ]);
        enter_battlefield(&mut s, "Tomik, Izzet Sparkmage");
        enter_battlefield(&mut s, "Twinflame Tyrant");
        let spell = move_to_hand(&mut s, "Lightning Bolt");
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        resolve_top(&mut s); // prowess
        let life = s.life(1);
        resolve_top(&mut s);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert_eq!(s.action_space().actions.len(), 2);
        choose_mode(&mut s, first);
        settle(&mut s);
        results.push(life - s.life(1));
    }
    results.sort_unstable();
    assert_eq!(results, [7, 8]);
}

#[test]
fn yuriko_combat_lock_overrides_free_casts_and_stingcasters_flashback() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, plant_in_graveyard},
        play::{castable, enter_until_target, settle},
    };
    use managym::{flow::turn::StepKind, state::target::Target};

    let mut s = five_color_unfunded_setup(&[
        "Yuriko, Blade of the Mighty",
        "Omnipresence",
        "Stingcaster Mage",
        "Lightning Bolt",
    ]);
    let flashback = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    enter_until_target(&mut s, "Stingcaster Mage");
    assert!(s.choose_target(Target::GraveyardCard(flashback)));
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Omnipresence");
    s.force_permanent_on_battlefield(0, "Yuriko, Blade of the Mighty");
    let free = move_to_hand(&mut s, "Lightning Bolt");
    assert!(castable(&mut s, free));
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, flashback));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.advance_default_action();
    assert!(!castable(&mut s, free));
    assert!(!castable(&mut s, flashback));
    s.advance_to_active_step(0, StepKind::End);
    assert!(castable(&mut s, free));
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, flashback));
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
        program: vec![Effect::gain_life(life)].into(),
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
            program: vec![Effect::gain_life(100)].into(),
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
        program: vec![
            Effect::gain_life(EffectValue::TriggeringAmount),
            Effect::return_to_hand(ObjectSelector::Remembered),
        ]
        .into(),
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
    pay_rest(&mut s);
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

    let mut s = five_color_setup(&["Desperate Futurescribe", "Gray Ogre", "Opt", "Consider"]);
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

    let mut both = s.clone();
    both.set_player_mana_pool(0, "UU");
    cast_owned(&mut both, "Consider");
    cast_owned(&mut both, "Opt");
    settle(&mut both);
    assert!(both.game().state.turn.history[0].scried);
    assert!(both.game().state.turn.history[0].surveilled);
    assert_eq!(counters(&both, ogre), 1);
    assert_eq!(observed(&both, ogre).power, 3);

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
fn grim_repriser_can_return_after_damage_dealt_before_it_died() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{can_activate_card, card_of, counters_of, zone_of},
        play::{activate_card, cast_owned, choose_mode, settle, target_opponent},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    let name = "Grim Repriser";
    let mut s = five_color_setup(&[name, "Lightning Bolt", "Vraska's Final Mercy"]);
    let repriser = put_onto_battlefield(&mut s, 0, name);
    let card = card_of(&s, repriser);
    let destroy = |s: &mut Scenario| {
        cast_owned(s, "Vraska's Final Mercy");
        choose_mode(s, 0);
        assert!(s.choose_target(Target::Permanent(repriser)));
        settle(s);
        assert_eq!(zone_of(s, card), Some(ZoneType::Graveyard));
    };
    let mut no_player_damage = s.clone();
    destroy(&mut no_player_damage);
    assert!(!can_activate_card(&no_player_damage, card));

    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    destroy(&mut s);
    assert!(can_activate_card(&s, card));
    activate_card(&mut s, card, 0);
    settle(&mut s);
    let returned = s.battlefield_permanents_named(0, name)[0];
    assert_eq!(counters_of(&s, returned, CounterKind::Finality), 1);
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
fn danitha_spear_triggers_once_for_two_opposing_targets_and_survives_countering() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{card_of, counters, now, zone_of},
        play::{cast_card, cast_owned, resolve_top, settle, target_opponent},
    };
    use managym::state::{stack_object::StackObject, target::Target, zone::ZoneType};

    let spear = "Danitha, Spear of Agony";
    let mut s = five_color_unfunded_setup(&[spear, "Arc Trail", "Gray Ogre", "Counterspell"]);
    let danitha = s.force_permanent_on_battlefield(0, spear);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.set_player_mana_pool(0, "CR");
    s.set_player_mana_pool(1, "UU");
    let trail = cast_owned(&mut s, "Arc Trail");
    assert!(s.choose_target(Target::Permanent(ogre)));
    target_opponent(&mut s);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::TriggeredAbility(_)]
    ));

    let mut ordinary = s.clone();
    resolve_top(&mut ordinary);
    assert_eq!(counters(&ordinary, danitha), 1);
    assert_eq!(zone_of(&ordinary, trail), Some(ZoneType::Stack));
    settle(&mut ordinary);
    assert_eq!(
        zone_of(&ordinary, card_of(&s, ogre)),
        Some(ZoneType::Graveyard)
    );
    ordinary.assert_life(1, 19);

    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(now(&s, trail))));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, trail), Some(ZoneType::Graveyard));
    assert_eq!(counters(&s, danitha), 0);
    settle(&mut s);
    assert_eq!(counters(&s, danitha), 1);
    assert_eq!(zone_of(&s, card_of(&s, ogre)), Some(ZoneType::Battlefield));
    s.assert_life(1, 20);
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
        vec![TargetRequirement::one(TargetSpec::creature_you_control())];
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
    let entrant = play_land(&mut s, "Forest");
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

    for (destroyed, boost) in [(forest, 0), (entrant, 3)] {
        let mut after_removal = s.clone();
        after_removal.pass_priority();
        activate(&mut after_removal, firebomb, 0);
        assert!(after_removal.choose_target(Target::Permanent(destroyed)));
        if after_removal.action_space().kind != ActionSpaceKind::Priority {
            pay_rest(&mut after_removal);
        }
        settle(&mut after_removal);
        assert!(after_removal.game().state.permanents[destroyed].is_none());
        assert_eq!(pt_modifications(&after_removal, target), (boost, boost));
    }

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
fn roiling_canopy_counts_both_forests_entering_together() {
    use crate::support::{
        game::{force_lands, plant_in_graveyard},
        inspect::pt_modifications,
        play::{cast, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::target::Target};

    let mut s = auto_setup(&[
        "Roiling Canopy",
        "Splendid Reclamation",
        "Gray Ogre",
        "Glory Seeker",
    ]);
    force_lands(&mut s, 0, "Forest", 4);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Glory Seeker");
    s.force_permanent_on_battlefield(0, "Roiling Canopy");
    for _ in 0..2 {
        plant_in_graveyard(&mut s, 0, "Forest");
    }

    cast(&mut s, "Splendid Reclamation");
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.battlefield_permanents_named(0, "Forest").len(), 6);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    s.step_action(0);
    assert!(s.choose_target(Target::Permanent(first)));
    assert!(s.choose_target(Target::Permanent(second)));
    assert_eq!(s.game().state.stack_objects.len(), 2);

    settle(&mut s);
    assert_eq!(pt_modifications(&s, first), (3, 3));
    assert_eq!(pt_modifications(&s, second), (3, 3));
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
    pay_rest(&mut s);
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
fn koth_of_the_homestead_lets_its_controller_order_both_plains_triggers() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::counters,
        play::{play_land, resolve_top},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, target::Target},
    };

    let mut s = five_color_unfunded_setup(&["Koth of the Homestead", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Koth of the Homestead");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let life = s.life(0);
    play_land(&mut s, "Plains");
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().actions.len(), 2);

    let mut first_results = Vec::new();
    for first in [0, 1] {
        let mut branch = s.clone();
        branch.step_action(first);
        assert!(branch.choose_target(Target::Permanent(ogre)));
        resolve_top(&mut branch);
        first_results.push((branch.life(0) - life, counters(&branch, ogre)));
        resolve_top(&mut branch);
        assert_eq!(branch.life(0), life + 1);
        assert_eq!(counters(&branch, ogre), 1);
    }
    first_results.sort_unstable();
    assert_eq!(first_results, [(0, 1), (1, 0)]);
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
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_card},
        inspect::{card_of, counters_of},
        play::{cast_card, resolve_top, resolve_until_priority},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            mana::Mana, permanent::CounterKind, player::ManaPayment, target::Target, zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&["Gardenize", "Gray Ogre", "Lightning Bolt"]);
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

    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(creature)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[creature].is_none());
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, gardenize, CounterKind::Charge), 3);

    let mut departed = s.clone();
    let object = card_of(&s, gardenize);
    move_card(&mut departed, object, ZoneType::Graveyard);
    assert!(departed.game().state.permanents[gardenize].is_none());
    for branch in [&mut s, &mut departed] {
        resolve_top(branch);
        assert_eq!(
            *branch.game().state.players[0].mana_pool.mana(),
            Mana::parse("GGG")
        );
    }
}

#[test]
fn proft_offers_payment_after_scry_and_surveil_finish_moving_cards() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{counters, library_top, now, zone_of},
        play::{activate, cast_owned, choose, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };

    let name = "Proft, Consulting Detective";
    let mut s = five_color_unfunded_setup(&[name, "Opt", "Surveillance Phantasm"]);
    let proft = s.force_permanent_on_battlefield(0, name);
    let phantasm = s.force_permanent_on_battlefield(0, "Surveillance Phantasm");
    let pinned = pin_top(&mut s, &["Island", "Plains", "Forest"]);

    let mut surveil = s.clone();
    surveil.set_player_mana_pool(0, "5U");
    activate(&mut surveil, phantasm, 0);
    pass_until(&mut surveil, ActionSpaceKind::LookAndSelect);
    select_card(&mut surveil, pinned[0]);
    pass_until(&mut surveil, ActionSpaceKind::PayOrNot);
    assert_eq!(zone_of(&surveil, pinned[0]), Some(ZoneType::Graveyard));
    assert_eq!(library_top(&surveil, 0), now(&surveil, pinned[1]));
    assert_eq!(counters(&surveil, proft), 0);
    choose(&mut surveil, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut surveil);
    assert_eq!(zone_of(&surveil, pinned[1]), Some(ZoneType::Hand));
    assert_eq!(counters(&surveil, proft), 1);

    s.set_player_mana_pool(0, "2U");
    cast_owned(&mut s, "Opt");
    pass_until(&mut s, ActionSpaceKind::Scry);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ScryCard {
                to_bottom: true,
                ..
            }
        )
    });
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, pinned[1]), Some(ZoneType::Hand));
    assert_eq!(library_top(&s, 0), now(&s, pinned[2]));
    assert_eq!(counters(&s, proft), 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, pinned[2]), Some(ZoneType::Hand));
    assert_eq!(counters(&s, proft), 1);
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
fn multiply_by_zero_overwrites_base_stats_but_not_pumps_or_counters() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield, set_counters},
        inspect::{card_of, zone_of},
        play::{cast_owned, choose_mode, settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    let name = "Fblthp, Knows the Way";
    let mut s = five_color_setup(&[name, "Multiply by Zero", "Perfected Theory", "Giant Growth"]);
    let fblthp = put_onto_battlefield(&mut s, 0, name);
    let card = card_of(&s, fblthp);
    for land in ["Island", "Forest"] {
        put_onto_battlefield(&mut s, 0, land);
    }
    assert_eq!(s.game().characteristics(fblthp).power, 2);
    for (earlier_base, pump) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut s = s.clone();
        if earlier_base {
            cast_owned(&mut s, "Perfected Theory");
            choose_mode(&mut s, 1);
            assert!(s.choose_target(Target::Permanent(fblthp)));
            settle(&mut s);
            let view = s.game().characteristics(fblthp);
            assert_eq!((view.power, view.toughness), (4, 5));
        }
        if pump {
            set_counters(&mut s, fblthp, CounterKind::PlusOnePlusOne, 1);
            cast_owned(&mut s, "Giant Growth");
            assert!(s.choose_target(Target::Permanent(fblthp)));
            settle(&mut s);
        }
        cast_owned(&mut s, "Multiply by Zero");
        assert!(s.choose_target(Target::Permanent(fblthp)));
        settle(&mut s);
        if pump {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
            let view = s.game().characteristics(fblthp);
            assert_eq!((view.power, view.toughness), (4, 4));
        } else {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
    }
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
    set_counters(&mut s, heir, CounterKind::Stun, 1);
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
    assert_eq!(counters_of(&decline, heir, CounterKind::Stun), 1);

    assert!(s.choose_target(Target::Permanent(heir)));
    settle(&mut s);
    assert_eq!(counters_of(&s, heir, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, heir, CounterKind::Stun), 3);
}

#[test]
fn graft_surgeon_copies_lethal_counters_before_opposing_pairs_cancel() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{card_of, offered_targets, zone_of},
        play::{cast, choose_mode, resolve_top, settle},
    };
    use managym::{
        flow::event::GameEvent,
        state::{game_object::Target, permanent::CounterKind, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Graft Surgeon", "Black Sun's Zenith", "Giant Spider"]);
    let surgeon = cast(&mut s, "Graft Surgeon");
    settle(&mut s);
    let source = s.battlefield_permanents_named(0, "Graft Surgeon")[0];
    set_counters(&mut s, source, CounterKind::Stun, 2);
    let spider = s.force_permanent_on_battlefield(0, "Giant Spider");
    let recipient = card_of(&s, spider);

    s.set_player_mana_pool(0, "BB3");
    cast(&mut s, "Black Sun's Zenith");
    choose_mode(&mut s, 3);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, surgeon), Some(ZoneType::Graveyard));
    assert_eq!(s.game().characteristics(spider).toughness, 1);
    assert_eq!(offered_targets(&s), [Target::Permanent(spider)]);

    // CR 704.8: the death trigger reads both opposing kinds before the SBA
    // that would remove pairs. The eventual toughness alone cannot show that.
    let before = s.game().state.events.len();
    assert!(s.choose_target(Target::Permanent(spider)));
    settle(&mut s);
    let mut placed: Vec<_> = s
        .game()
        .state
        .events
        .iter()
        .skip(before)
        .filter_map(|event| match event {
            GameEvent::CountersPut {
                permanent,
                kind,
                count,
                ..
            } if *permanent == spider => Some((*kind, *count)),
            _ => None,
        })
        .collect();
    placed.sort_unstable();
    assert_eq!(
        placed,
        [
            (CounterKind::PlusOnePlusOne, 1),
            (CounterKind::Stun, 2),
            (CounterKind::MinusOneMinusOne, 3),
        ]
    );
    assert_eq!(zone_of(&s, recipient), Some(ZoneType::Graveyard));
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
    let mut already_tapped = s.clone();
    already_tapped.game_mut().state.permanents[ogre]
        .as_mut()
        .unwrap()
        .tapped = true;
    activate_card(&mut already_tapped, dead, 0);
    assert!(already_tapped.choose_target(Target::Permanent(ogre)));
    settle(&mut already_tapped);
    assert_eq!(counters_of(&already_tapped, ogre, CounterKind::Stun), 1);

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
fn bestial_incursion_flashback_keeps_sorcery_timing() {
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        inspect::can_cast,
        play::{cast, castable, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};

    let mut s = five_color_unfunded_setup(&["Bestial Incursion", "Opt"]);
    let incursion = plant_in_graveyard(&mut s, 0, "Bestial Incursion");
    s.set_player_mana_pool(0, "5GU");
    assert!(castable(&mut s, incursion));
    cast(&mut s, "Opt");
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(
        !can_cast(&s, incursion),
        "own main phase with a spell on the stack"
    );
    settle(&mut s);
    assert!(
        can_cast(&s, incursion),
        "own main phase with the stack empty"
    );

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "5G");
    assert!(!castable(&mut s, incursion), "opponent's main phase");
}

#[test]
fn bestial_incursion_can_flash_back_at_first_priority_after_discard() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{can_cast, now, top_spell, zone_of},
        play::{cast, choose, resolve_top, select_card, spend_colorless},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::PlayerId, mana::Mana, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&["Bestial Incursion", "Chart a Course"]);
    let incursion = move_to_hand(&mut s, "Bestial Incursion");
    s.set_player_mana_pool(0, "6GU");
    cast(&mut s, "Chart a Course");
    spend_colorless(&mut s);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("5G")
    );
    resolve_top(&mut s);
    select_card(&mut s, incursion);

    assert_eq!(zone_of(&s, incursion), Some(ZoneType::Graveyard));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(can_cast(&s, incursion));
    let incursion = now(&s, incursion);
    choose(
        &mut s,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == incursion),
    );
    assert_eq!(top_spell(&s).cast_from, ZoneType::Graveyard);
    assert_eq!(top_spell(&s).leave_stack, LeaveStack::Exile);
}

#[test]
fn bestial_incursion_flashback_prices_the_alternative_cost_then_taxes_then_discounts() {
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        inspect::{top_spell, zone_of},
        play::{cast_card, castable, settle},
    };
    use managym::{
        agent::observation::Observation,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_unfunded_setup(&[
        "Bestial Incursion",
        "Thalia, Guardian of Thraben",
        "Geist of Saint Thalia",
    ]);
    let incursion = plant_in_graveyard(&mut s, 0, "Bestial Incursion");
    s.set_player_mana_pool(0, "3G");
    assert!(
        !castable(&mut s, incursion),
        "printed cost is not flashback cost"
    );
    s.set_player_mana_pool(0, "5G");
    assert!(castable(&mut s, incursion));
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    assert!(
        !castable(&mut s, incursion),
        "Thalia adds {{1}} to flashback"
    );
    s.set_player_mana_pool(0, "6G");
    assert!(castable(&mut s, incursion));

    // A reduction larger than the base generic cost distinguishes applying it
    // after the tax from clamping it to zero before the tax is added.
    let geist = s.force_permanent_on_battlefield(0, "Geist of Saint Thalia");
    let geist = s.game().permanent_object(geist).unwrap();
    s.game_mut().state[geist].statics =
        vec![CostModification::reduce(CostSubject::spells(CardPredicate::noncreature()), 6).into()];
    s.set_player_mana_pool(0, "G");
    assert!(castable(&mut s, incursion));
    cast_card(&mut s, incursion);
    assert_eq!(top_spell(&s).spent.total(), 1);
    let observation = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(observation.stack_objects[0].effective_mana_value(), Some(4));
    settle(&mut s);
    assert_eq!(zone_of(&s, incursion), Some(ZoneType::Exile));
}

#[test]
fn bestial_incursion_flashback_exiles_on_resolution_counter_or_return_to_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library, plant_in_graveyard},
        inspect::{now, zone_of},
        play::{cast_card, choose_mode, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Bestial Incursion", "Counterspell", "Fatehold Charm"]);
    let incursion = plant_in_graveyard(&mut s, 0, "Bestial Incursion");
    let hand_incursion = move_from_library(&mut s, 0, "Bestial Incursion", ZoneType::Hand);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let charm = move_from_library(&mut s, 1, "Fatehold Charm", ZoneType::Hand);
    s.set_player_mana_pool(0, "5G");
    s.set_player_mana_pool(1, "WUU");

    let mut ordinary = s.clone();
    cast_card(&mut ordinary, hand_incursion);
    ordinary.pass_priority();
    cast_card(&mut ordinary, charm);
    choose_mode(&mut ordinary, 1);
    assert!(ordinary.choose_target(Target::StackSpell(now(&ordinary, hand_incursion))));
    settle(&mut ordinary);
    assert_eq!(zone_of(&ordinary, hand_incursion), Some(ZoneType::Hand));

    cast_card(&mut s, incursion);
    let spell = now(&s, incursion);
    let mut resolved = s.clone();
    settle(&mut resolved);
    assert_eq!(zone_of(&resolved, incursion), Some(ZoneType::Exile));
    assert_eq!(
        resolved
            .battlefield_permanents_named(0, "Beast Token")
            .len(),
        1
    );

    s.pass_priority();
    let mut countered = s.clone();
    cast_card(&mut countered, counter);
    assert!(countered.choose_target(Target::StackSpell(spell)));
    settle(&mut countered);
    assert_eq!(zone_of(&countered, incursion), Some(ZoneType::Exile));
    assert!(countered
        .battlefield_permanents_named(0, "Beast Token")
        .is_empty());

    cast_card(&mut s, charm);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    assert_eq!(zone_of(&s, incursion), Some(ZoneType::Exile));
    assert!(s.battlefield_permanents_named(0, "Beast Token").is_empty());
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
    use managym::state::{
        card::{CardType, Keyword},
        subtype::subtype_corresponds_to,
    };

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
    let view = s.game().characteristics(sculpture);
    for (subtype, kind) in [
        ("Sculpture", CardType::Creature),
        ("Treasure", CardType::Artifact),
    ] {
        assert!(view.has_subtype(subtype));
        assert!(subtype_corresponds_to(subtype, kind));
    }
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
fn vraska_soul_of_stone_creates_its_token_before_its_spell_and_after_a_counter() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{now, zone_of},
        play::{cast_card, cast_owned, resolve_top, settle},
    };
    use managym::state::{target::Target, zone::ZoneType};

    let name = "Vraska, Soul of Stone";
    let token = "Sculpture Treasure Token";
    let mut s = five_color_unfunded_setup(&[name, "Sol Ring", "Counterspell"]);
    s.force_permanent_on_battlefield(0, name);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.set_player_mana_pool(0, "C");
    s.set_player_mana_pool(1, "UU");
    let ring = cast_owned(&mut s, "Sol Ring");
    assert!(s.battlefield_permanents_named(0, token).is_empty());

    let mut ordinary = s.clone();
    resolve_top(&mut ordinary);
    assert_eq!(ordinary.battlefield_permanents_named(0, token).len(), 1);
    assert_eq!(zone_of(&ordinary, ring), Some(ZoneType::Stack));
    settle(&mut ordinary);
    assert_eq!(zone_of(&ordinary, ring), Some(ZoneType::Battlefield));

    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(now(&s, ring))));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ring), Some(ZoneType::Graveyard));
    assert!(s.battlefield_permanents_named(0, token).is_empty());
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, token).len(), 1);
}

#[test]
fn vraska_the_cutting_glare_needs_six_lands_and_pays_the_targets_controller() {
    use crate::support::{
        game::{five_color_setup, force_lands, move_card, until_end_of_turn},
        inspect::{card_of, offered_targets},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::Target,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Vraska, the Cutting Glare", "Gray Ogre"]);
    force_lands(&mut s, 0, "Forest", 5);
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "BBG");

    // Five lands: the intervening "if" stops the trigger (CR 603.4).
    let mut five = s.clone();
    cast(&mut five, "Vraska, the Cutting Glare");
    resolve_top(&mut five);
    assert!(five.game().state.stack_objects.is_empty());
    assert!(five
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());

    let sixth_land = s.force_permanent_on_battlefield(0, "Forest");
    cast(&mut s, "Vraska, the Cutting Glare");
    resolve_top(&mut s);
    assert_eq!(offered_targets(&s), [Target::Permanent(enemy)]);
    assert!(s.choose_target(Target::Permanent(enemy)));

    let mut lost_land = s.clone();
    let land_card = card_of(&lost_land, sixth_land);
    move_card(&mut lost_land, land_card, ZoneType::Graveyard);
    settle(&mut lost_land);
    assert!(lost_land.game().state.permanents[enemy].is_some());
    assert!(lost_land
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());

    until_end_of_turn(
        &mut s,
        enemy,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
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

#[test]
fn omniscience_cast_survives_sacrificing_its_permission_source() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, top_spell, zone_of},
        play::{cast_card, choose, settle},
    };
    use managym::agent::action::Action;
    use managym::state::{
        card::{AdditionalCost, SacrificeCost},
        player::ManaPayment,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Omniscience", "Divination", "Bear Cub"]);
    let omniscience = s.force_permanent_on_battlefield(0, "Omniscience");
    let source = card_of(&s, omniscience);
    s.force_permanent_on_battlefield(0, "Bear Cub");
    let spell = force_new_card_in_hand(&mut s, 0, "Divination");
    s.game_mut().state[spell]
        .additional_costs
        .push(AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            predicate: CardPredicate::default(),
            count: 1,
            another: false,
        })));
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == source),
    );
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&s).spent.total(), 0);
    assert_eq!(top_spell(&s).leave_stack, LeaveStack::Normal);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
}

// Release notes: fra/empower-jace #2–3 (CR 701.71a)
#[test]
fn no_admittance_chooses_an_existing_copied_jace_not_a_card() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, counters_of, offered_cards_with_aliases},
        play::{cast, resolve_top, select_card, settle, target_opponent},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };
    let walker = "The Theorist, Jace Beleren";
    let mut s = response_priority_setup(&[walker, "Extravagant Replication", "No Admittance"]);
    s.game_mut().skip_trivial = false;
    let original = crate::support::game::enter_battlefield(&mut s, walker);
    s.force_permanent_on_battlefield(0, "Extravagant Replication");
    let loyalty = counters_of(&s, original, CounterKind::Loyalty);
    cast(&mut s, "No Admittance");
    target_opponent(&mut s);
    settle(&mut s);
    let [jace] = s.battlefield_permanents_named(0, "Jace Token")[..] else {
        panic!("the Jace card does not prevent token creation");
    };
    assert_eq!(counters_of(&s, original, CounterKind::Loyalty), loyalty);

    s.advance_to_active_step(0, StepKind::Upkeep);
    crate::support::play::pass_until(
        &mut s,
        managym::agent::action::ActionSpaceKind::ChooseTarget,
    );
    assert!(s.choose_target(Target::Permanent(original)));
    crate::support::play::pass_until(&mut s, managym::agent::action::ActionSpaceKind::LegendRule);
    let copied = s
        .battlefield_permanents_named(0, walker)
        .into_iter()
        .find(|id| *id != original)
        .expect("the copied Jace token");
    let token = card_of(&s, copied);
    select_card(&mut s, token);
    settle(&mut s);
    assert!(s.game().permanent_object(original).is_none());
    let copied_loyalty = counters_of(&s, copied, CounterKind::Loyalty);

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "No Admittance");
    target_opponent(&mut s);
    resolve_top(&mut s);
    let candidates = offered_cards_with_aliases(&s);
    assert_eq!(candidates.len(), 2);
    assert!(candidates.contains(&card_of(&s, jace)));
    let chosen = card_of(&s, copied);
    assert!(candidates.contains(&chosen));
    select_card(&mut s, chosen);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Jace Token"), [jace]);
    assert_eq!(
        counters_of(&s, copied, CounterKind::Loyalty),
        copied_loyalty + 1
    );
    assert_eq!(counters_of(&s, jace, CounterKind::Loyalty), 1);
}

// Release notes: fra/heartwood #1 (CR 111.10x)
#[test]
fn aerid_konstraris_heartwood_produces_red_or_green_not_both() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, tapped},
        play::{activate, choose_mode, settle},
    };
    use managym::state::{
        card::CardType,
        game_object::ObjectKind,
        mana::{Color, Mana},
    };

    let mut s = response_priority_setup(&["Aerid Konstrari"]);
    s.set_player_mana_pool(0, "1RGG");
    crate::support::play::cast(&mut s, "Aerid Konstrari");
    settle(&mut s);
    let [wood] = s.battlefield_permanents_named(0, "Heartwood Token")[..] else {
        panic!("Aerid creates one Heartwood");
    };
    let view = s.game().characteristics(wood);
    assert_eq!(view.types.types, [CardType::Artifact].into());
    assert_eq!(view.subtypes, ["Heartwood"]);
    assert_eq!(view.activated_abilities.len(), 1);
    assert_eq!(s.game().state[card_of(&s, wood)].kind(), ObjectKind::Token);
    assert_eq!(
        view.colors,
        [Color::Red, Color::Green].into_iter().collect()
    );
    let mut produced = vec![];
    for mode in 0..2 {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, "");
        activate(&mut branch, wood, 0);
        choose_mode(&mut branch, mode);
        settle(&mut branch);
        assert!(tapped(&branch, wood));
        produced.push(branch.game().state.players[0].mana_pool.mana().mana);
    }
    assert!(produced.contains(&Mana::parse("R").mana));
    assert!(produced.contains(&Mana::parse("G").mana));
}

// Release notes: fra/flashback #1, #3–5 (CR 702.34a, 601.2f, 202.3)
#[test]
fn bestial_incursion_pays_flashback_and_exiles_on_any_departure() {
    crate::support::cards::flashback_cast_and_departure("Bestial Incursion", "5G", 4);
}

// Release notes: fra/flashback #2, #5–6 (CR 117.1a, 702.34a, 117.3b)
#[test]
fn bestial_incursion_follows_sorcery_timing_after_mill() {
    crate::support::cards::flashback_after_mill("Think Twice", "Bestial Incursion");
}

// Release notes: fra/prepare #1–2 (CR 723.3, 723.4)
#[test]
fn diviner_is_only_a_creature_in_hand_on_the_stack_and_in_the_graveyard() {
    use crate::support::{
        game::{move_to_hand, plant_in_graveyard, response_priority_setup},
        inspect::{now, offered_targets},
        play::{cast, cast_card, cast_profiles, resolve_top},
    };
    use managym::state::{
        card::SpellProfile,
        game_object::{PlayerId, Target},
    };

    let mut s = response_priority_setup(&["Diviner of Victory", "Stingcaster Mage", "Think Twice"]);
    s.game_mut().skip_trivial = false;
    let diviner = move_to_hand(&mut s, "Diviner of Victory");
    s.set_player_mana_pool(0, "3UUUR");
    assert_eq!(cast_profiles(&mut s, diviner), [SpellProfile::Front]);
    let mut hand_cast = s.clone();
    cast_card(&mut hand_cast, diviner);
    let spell = &hand_cast.game().state[now(&hand_cast, diviner)];
    assert!(spell.types.is_creature() && spell.name == "Diviner of Victory");

    let in_grave = plant_in_graveyard(&mut s, 0, "Diviner of Victory");
    let instant = plant_in_graveyard(&mut s, 0, "Think Twice");
    let grave_card = &s.game().state[in_grave];
    assert!(grave_card.types.is_creature() && grave_card.mana_value_with_x(0) == 1);
    cast(&mut s, "Stingcaster Mage");
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(offered_targets(&s).contains(&Target::GraveyardCard(instant)));
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(in_grave)));
}

// Release notes: fra/prepare #4 (CR 723.3c)
#[test]
fn unwind_history_follows_diviners_current_controller() {
    use crate::support::{
        game::{move_from_library, response_priority_setup},
        inspect::{find_owned_card_off_battlefield, top_spell},
        play::{cast_card, castable, enter_and_settle, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };
    let mut s = response_priority_setup(&["Diviner of Victory", "Act of Treason", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    enter_and_settle(&mut s, "Diviner of Victory");
    let diviner = s.battlefield_permanents_named(0, "Diviner of Victory")[0];
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let history = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "1U");
    assert!(
        !castable(&mut s, history),
        "the original controller has no opposing target"
    );
    s.advance_to_active_step(1, StepKind::Main);
    let treason = move_from_library(&mut s, 1, "Act of Treason", ZoneType::Hand);
    s.set_player_mana_pool(1, "3UR");
    cast_card(&mut s, treason);
    assert!(s.choose_target(Target::Permanent(diviner)));
    settle(&mut s);
    s.set_player_mana_pool(1, "1U");
    cast_card(&mut s, history);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(top_spell(&s).controller, PlayerId(1));
    settle(&mut s);
    assert!(s.game().permanent_object(ogre).is_none());
    s.assert_zone_size(0, ZoneType::Exile, 0);
}

#[test]
fn battlefield_mana_value_drops_the_announced_x() {
    use crate::support::{
        inspect::{find_owned_card_off_battlefield, now, zone_of},
        play::{cast, cast_card, enter_and_settle, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = auto_setup(&[
        "Diviner of Victory",
        "Your Fate Ends Here",
        "Vindictive Triumph",
        "Fblthp, Knows the Way",
        "Shivan Dragon",
    ]);
    s.game_mut().skip_trivial = false;
    enter_and_settle(&mut s, "Diviner of Victory");
    s.advance_to_active_step(1, StepKind::Main);
    let card = cast_fblthp_for_five(&mut s, 1);
    let fblthp = s.battlefield_permanents_named(1, "Fblthp, Knows the Way")[0];
    let dragon = s.force_permanent_on_battlefield(1, "Shivan Dragon");
    s.advance_to_active_step(0, StepKind::Main);

    let mut removal = s.clone();
    removal.set_player_mana_pool(0, "2W");
    cast(&mut removal, "Your Fate Ends Here");
    assert!(!removal.choose_target(Target::Permanent(fblthp)));
    assert!(removal.choose_target(Target::Permanent(dragon)));
    settle(&mut removal);
    assert_eq!(
        zone_of(&removal, now(&removal, card)),
        Some(ZoneType::Battlefield)
    );

    let mut theft = s.clone();
    theft.set_player_mana_pool(0, "WBB");
    cast(&mut theft, "Vindictive Triumph");
    assert!(theft.choose_target(Target::Permanent(fblthp)));
    settle(&mut theft);
    let [stolen] = theft.battlefield_permanents_named(0, "Fblthp, Knows the Way")[..] else {
        panic!("the mana value two creature returns under your control");
    };
    assert!(
        theft.game().state.permanents[stolen]
            .as_ref()
            .unwrap()
            .tapped
    );

    let history = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, history);
    assert!(!s.choose_target(Target::Permanent(dragon)));
    assert!(s.choose_target(Target::Permanent(fblthp)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Hand));
}

// Release notes: fra/prepare #6–8 (CR 723.2b, 723.3a, 723.3c)
#[test]
fn diviner_keeps_its_spell_through_ability_type_and_copy_changes() {
    use crate::support::{
        game::{response_priority_setup, until_end_of_turn},
        inspect::{card_of, find_owned_card_off_battlefield},
        play::{cast_card, enter_and_settle, settle},
    };
    use managym::state::{
        card::{CardType, InsetSpell},
        effect::Modification,
        game_object::{CopiableValues, Target},
        zone::ZoneType,
    };
    let mut s = response_priority_setup(&["Diviner of Victory", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    enter_and_settle(&mut s, "Diviner of Victory");
    let diviner = s.battlefield_permanents_named(0, "Diviner of Victory")[0];
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let island = s.force_permanent_on_battlefield(0, "Island");
    let history = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    let copy = |s: &Scenario, source| {
        let object = &s.game().state[card_of(s, source)];
        Modification::Copy(std::sync::Arc::new(CopiableValues {
            definition_id: object.definition_id.catalog_id(),
            definition: managym::cards::content_pack::default_content_pack().object_row(object),
            faces: None,
            copy_overrides_faces: false,
            copy: None,
        }))
    };
    let receiver = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let diviner_values = copy(&s, diviner);
    until_end_of_turn(&mut s, receiver, diviner_values);
    assert_eq!(
        s.game().characteristics(receiver).name,
        "Diviner of Victory"
    );
    s.assert_zone_size(0, ZoneType::Exile, 1);
    assert!(!s
        .game()
        .state
        .effects
        .on(card_of(&s, receiver))
        .any(|effect| effect.modification == Modification::Prepared));

    let island_values = copy(&s, island);
    for modification in [
        Modification::LoseAllAbilities,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
        island_values,
    ] {
        let mut branch = s.clone();
        until_end_of_turn(&mut branch, diviner, modification.clone());
        let view = branch.game().characteristics(diviner);
        if matches!(modification, Modification::LoseAllAbilities) {
            assert!(view.triggered_abilities.is_empty());
            assert!(matches!(
                &branch.game().state[card_of(&branch, diviner)].inset,
                Some(InsetSpell::Prepared(_))
            ));
        } else {
            assert!(!view.types.is_creature());
        }
        assert_eq!(
            find_owned_card_off_battlefield(&branch, 0, "Unwind History"),
            history
        );
        branch.set_player_mana_pool(0, "1U");
        cast_card(&mut branch, history);
        assert!(branch.choose_target(Target::Permanent(ogre)));
        settle(&mut branch);
        assert!(branch.game().permanent_object(ogre).is_none());
    }
}

// Release notes: fra/prepare #9–10 (CR 723.3a)
#[test]
fn codie_cannot_prepare_an_ogre_or_duplicate_a_prepared_diviner() {
    use crate::support::{
        game::response_priority_setup,
        inspect::find_owned_card_off_battlefield,
        play::{activate, enter_and_settle, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s =
        response_priority_setup(&["Diviner of Victory", "Codie, Ravenous Codex", "Gray Ogre"]);
    let codie = s.force_permanent_on_battlefield(0, "Codie, Ravenous Codex");
    crate::support::game::clear_summoning_sickness(&mut s, codie);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "Diviner of Victory");
    let history = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "WUBRG");
    activate(&mut s, codie, 0);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 1);
    assert_eq!(
        find_owned_card_off_battlefield(&s, 0, "Unwind History"),
        history
    );
}

// Release notes: fra/prepare #11, #15 (CR 723.3b–c, 608.2b)
#[test]
fn coursework_removes_the_prepare_copy_and_a_fizzled_cast_still_spends_it() {
    use crate::support::{
        game::{move_from_library, response_priority_setup},
        inspect::{card_of, find_owned_card_off_battlefield, zone_of},
        play::{cast_card, castable, enter_and_settle, settle},
    };
    use managym::state::{effect::Modification, game_object::Target, zone::ZoneType};
    let mut s =
        response_priority_setup(&["Diviner of Victory", "Infinite Coursework", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_and_settle(&mut s, "Diviner of Victory");
    let diviner = s.battlefield_permanents_named(0, "Diviner of Victory")[0];
    let history = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "3UU");
    let mut coursework = s.clone();
    let aura = move_from_library(&mut coursework, 0, "Infinite Coursework", ZoneType::Hand);
    cast_card(&mut coursework, aura);
    assert!(coursework.choose_target(Target::Permanent(diviner)));
    settle(&mut coursework);
    assert_eq!(zone_of(&coursework, history), None);
    assert!(!castable(&mut coursework, history));
    assert!(coursework
        .game()
        .characteristics(diviner)
        .triggered_abilities
        .is_empty());

    cast_card(&mut s, history);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let target = card_of(&s, ogre);
    s.game_mut().move_object(target, ZoneType::Graveyard);
    let source = card_of(&s, diviner);
    assert!(!s
        .game()
        .state
        .effects
        .on(source)
        .any(|effect| effect.modification == Modification::Prepared));
    let library = s.zone_size(0, ZoneType::Library);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Library),
        library,
        "no surveil on fizzle"
    );
    s.assert_zone_size(0, ZoneType::Exile, 0);
}

// Release notes: fra/prepare #12 (CR 723.5)
#[test]
fn unwind_history_is_a_name_without_a_separate_card() {
    crate::support::cards::assert_nameable_inset("Diviner of Victory", "Unwind History");
}

// Release notes: fra/prepare #13 (CR 723.3c, 118.9)
#[test]
fn diviners_prepare_copy_can_be_cast_free_and_still_unprepares_it() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{card_of, find_owned_card_off_battlefield, top_spell},
        play::{cast_card, castable, enter_and_settle, settle},
    };
    use managym::{
        flow::cast_permission::PlayGrant,
        state::{
            effect::Modification,
            game_object::{PlayerId, Target},
            permission::{PlayCost, PlayDuration, PlayTerms},
        },
    };
    let mut s = response_priority_setup(&["Diviner of Victory", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_and_settle(&mut s, "Diviner of Victory");
    let diviner = s.battlefield_permanents_named(0, "Diviner of Victory")[0];
    let history = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, history));
    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        history,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms {
            cost: PlayCost::WithoutPayingManaCost,
            ..PlayTerms::default()
        },
    ));
    cast_card(&mut s, history);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(top_spell(&s).spent.total(), 0);
    assert!(top_spell(&s).from_prepared);
    settle(&mut s);
    assert!(s.game().permanent_object(ogre).is_none());
    let source = card_of(&s, diviner);
    assert!(!s
        .game()
        .state
        .effects
        .on(source)
        .any(|effect| effect.modification == Modification::Prepared));
}

// Release notes: fra/prepare #14 (CR 723.3c)
#[test]
fn croaking_counterpart_does_not_make_diviners_unwind_history_a_frog() {
    use crate::support::{
        game::response_priority_setup,
        inspect::find_owned_card_off_battlefield,
        play::{cast, enter_and_settle, settle},
    };
    use managym::state::{game_object::Target, mana::Color, zone::ZoneType};
    let mut s = response_priority_setup(&["Diviner of Victory", "Croaking Counterpart"]);
    s.game_mut().skip_trivial = false;
    enter_and_settle(&mut s, "Diviner of Victory");
    let [diviner] = s.battlefield_permanents_named(0, "Diviner of Victory")[..] else {
        panic!("expected an original Diviner");
    };
    let original = find_owned_card_off_battlefield(&s, 0, "Unwind History");
    s.set_player_mana_pool(0, "1GU");
    cast(&mut s, "Croaking Counterpart");
    assert!(s.choose_target(Target::Permanent(diviner)));
    settle(&mut s);
    let frog = s
        .battlefield_permanents_named(0, "Diviner of Victory")
        .into_iter()
        .find(|id| *id != diviner)
        .unwrap();
    let view = s.game().characteristics(frog);
    assert!(view.has_subtype("Frog"));
    assert_eq!(view.colors, [Color::Green].into_iter().collect());
    let exiled = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, managym::state::game_object::PlayerId(0));
    assert_eq!(exiled.len(), 2);
    let spell = &s.game().state[*exiled.iter().find(|id| **id != original).unwrap()];
    assert_eq!(spell.name, "Unwind History");
    assert!(
        spell
            .types
            .types
            .contains(&managym::state::card::CardType::Sorcery)
            && !spell.has_subtype("Frog")
    );
    assert_eq!(spell.colors(), [Color::Blue].into_iter().collect());
    assert_eq!((spell.power, spell.toughness), (None, None));
}

#[test]
fn fra_life_gain_triggers_once_per_simultaneous_lifelink_source() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::{card_of, counters, counters_of},
        play::{activate, attack_with_group, enter_and_settle, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::{event::GameEvent, turn::StepKind},
        state::{game_object::PlayerId, permanent::CounterKind},
    };

    let mut s = five_color_setup(&[
        "Ajani Resolute",
        "Lyra, Archangel of Dawn",
        "Titanbones, Towering Heart",
        "Unflinching Hortimancer",
        "Way of the Mentor",
        "Healer's Hawk",
        "Enlightened Confidant",
    ]);
    let ajani = s.force_permanent_on_battlefield(0, "Ajani Resolute");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 5);
    activate(&mut s, ajani, 1);
    settle(&mut s);
    let cat = s.battlefield_permanents_named(0, "Ajani's Pridemate")[0];
    let lyra = s.force_permanent_on_battlefield(0, "Lyra, Archangel of Dawn");
    let titanbones = s.force_permanent_on_battlefield(0, "Titanbones, Towering Heart");
    let hortimancer = s.force_permanent_on_battlefield(0, "Unflinching Hortimancer");
    let way = enter_and_settle(&mut s, "Way of the Mentor");
    let attackers = ["Healer's Hawk", "Enlightened Confidant"]
        .map(|name| s.force_permanent_on_battlefield(0, name));
    for attacker in attackers {
        clear_summoning_sickness(&mut s, attacker);
    }

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    for _ in 0..12 {
        if s.action_space().kind != ActionSpaceKind::OrderTriggers {
            break;
        }
        s.step_action(0);
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    s.assert_life(0, 23);
    s.assert_life(1, 17);
    let mut gains: Vec<_> = s
        .drain_events()
        .into_iter()
        .filter_map(|event| match event {
            GameEvent::LifeChanged {
                player: PlayerId(0),
                old,
                new,
                ..
            } if new > old => Some(new - old),
            _ => None,
        })
        .collect();
    gains.sort_unstable();
    assert_eq!(gains, [1, 2]);

    let stack = &s.game().state.stack_objects;
    assert_eq!(stack.len(), 12);
    for source in [ajani, cat, lyra, titanbones, hortimancer]
        .map(|id| card_of(&s, id))
        .into_iter()
        .chain([way])
    {
        assert_eq!(
            stack
                .iter()
                .filter(|item| item.source_object() == source)
                .count(),
            2,
            "{} must trigger for each source of life gain",
            s.game().state[source].name
        );
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, ajani, CounterKind::Loyalty), 5);
    assert_eq!(counters(&s, cat), 2);
    assert_eq!(counters(&s, lyra), 2);
    assert_eq!(counters(&s, titanbones), 4);
    assert_eq!(counters(&s, hortimancer), 2);
}

#[test]
fn fra_life_gain_counters_resolve_after_lethal_combat_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::{card_of, counters},
        play::{activate, attack_with_group, choose, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::permanent::CounterKind,
    };

    for (victim_name, blocker_name, added) in [
        ("Ajani's Pridemate", "Runeclaw Bear", 1),
        ("Serra Angel", "Serra Angel", 1),
        ("Titanbones, Towering Heart", "Hill Giant", 2),
        ("Unflinching Hortimancer", "Llanowar Elves", 1),
    ] {
        let mut names = vec!["Healer's Hawk", blocker_name];
        match victim_name {
            "Ajani's Pridemate" => names.push("Ajani Resolute"),
            "Serra Angel" => names.push("Lyra, Archangel of Dawn"),
            _ => names.push(victim_name),
        }
        let mut s = five_color_setup(&names);
        let victim = if victim_name == "Ajani's Pridemate" {
            let ajani = s.force_permanent_on_battlefield(0, "Ajani Resolute");
            set_counters(&mut s, ajani, CounterKind::Loyalty, 5);
            activate(&mut s, ajani, 1);
            settle(&mut s);
            s.battlefield_permanents_named(0, victim_name)[0]
        } else {
            s.force_permanent_on_battlefield(0, victim_name)
        };
        let source = if victim_name == "Serra Angel" {
            s.force_permanent_on_battlefield(0, "Lyra, Archangel of Dawn")
        } else {
            victim
        };
        let source_object = card_of(&s, source);
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        let blocker = s.force_permanent_on_battlefield(1, blocker_name);

        for attacker in [victim, hawk] {
            clear_summoning_sickness(&mut s, attacker);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[victim, hawk]);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);

        for (mut branch, lethal) in [(s.clone(), false), (s, true)] {
            if lethal {
                choose(&mut branch, |action| {
                    matches!(action, Action::DeclareBlocker { blocker: b, attacker: Some(a), .. }
                        if *b == blocker && *a == victim)
                });
            } else {
                branch.decline_block();
            }
            branch.advance_to_active_step(0, StepKind::CombatDamage);
            pass_until(&mut branch, ActionSpaceKind::Priority);
            branch.assert_life(0, 21);
            assert!(branch
                .game()
                .state
                .stack_objects
                .iter()
                .any(|item| { item.source_object() == source_object }));
            if lethal {
                assert!(branch
                    .battlefield_permanents_named(0, victim_name)
                    .is_empty());
            } else {
                assert_eq!(counters(&branch, victim), 0);
            }
            settle(&mut branch);
            if lethal {
                assert!(branch
                    .battlefield_permanents_named(0, victim_name)
                    .is_empty());
            } else {
                assert_eq!(counters(&branch, victim), added);
            }
        }
    }
}

/// A fresh `name` that has not yet had an upkeep, plus the scenario around it.
fn unprepared_upkeep_creature(name: &str) -> (Scenario, managym::state::game_object::PermanentId) {
    use crate::support::game::response_priority_setup;
    let mut s = response_priority_setup(&[name, "Gray Ogre"]);
    let creature = s.force_permanent_on_battlefield(0, name);
    (s, creature)
}

/// Run player 0's next upkeep, resolve the trigger, and report the prepared
/// copy named `spell` plus whether the creature is prepared.
fn through_upkeep(
    s: &mut Scenario,
    creature: managym::state::game_object::PermanentId,
    spell: &str,
) -> Option<managym::state::game_object::ObjectId> {
    use crate::support::play::settle;
    use managym::state::{effect::Modification, game_object::PlayerId, zone::ZoneType};
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
    settle(s);
    let prepared = s
        .game()
        .effects_on(creature)
        .any(|effect| effect.modification == Modification::Prepared);
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .find(|id| s.game().state[*id].name == spell);
    assert_eq!(prepared, copy.is_some(), "{spell} follows the designation");
    copy
}

fn is_unprepared(s: &Scenario, creature: managym::state::game_object::PermanentId) -> bool {
    use managym::state::effect::Modification;
    !s.game()
        .effects_on(creature)
        .any(|effect| effect.modification == Modification::Prepared)
}

#[test]
fn paradox_shaper_prepares_at_upkeep_mills_three_and_bottoms_a_graveyard_card() {
    use crate::support::{
        game::plant_in_graveyard,
        play::{activate, cast_card, castable, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };
    let (mut s, shaper) = unprepared_upkeep_creature("Paradox Shaper");
    assert!(is_unprepared(&s, shaper));
    let omit = through_upkeep(&mut s, shaper, "Omit Variables").expect("upkeep prepares it");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "UB");
    assert!(castable(&mut s, omit));
    let (library, graveyard) = (
        s.zone_size(0, ZoneType::Library),
        s.zone_size(0, ZoneType::Graveyard),
    );
    cast_card(&mut s, omit);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Library, library - 3);
    s.assert_zone_size(0, ZoneType::Graveyard, graveyard + 3);
    assert!(is_unprepared(&s, shaper), "casting the copy unprepares it");

    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let (library, graveyard) = (
        s.zone_size(0, ZoneType::Library),
        s.zone_size(0, ZoneType::Graveyard),
    );
    s.set_player_mana_pool(0, "CC");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, shaper, 0);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Library, library + 1);
    s.assert_zone_size(0, ZoneType::Graveyard, graveyard - 1);
}

#[test]
fn stingerquill_voxmancer_prepares_at_upkeep_and_vicious_verse_pings_an_opponent() {
    use crate::support::play::{cast_card, settle};
    use managym::{
        flow::turn::StepKind,
        state::game_object::{PlayerId, Target},
    };
    let (mut s, voxmancer) = unprepared_upkeep_creature("Stingerquill Voxmancer");
    let verse = through_upkeep(&mut s, voxmancer, "Vicious Verse").expect("upkeep prepares it");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, verse);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 20);
    assert!(is_unprepared(&s, voxmancer));
}

#[test]
fn woodwork_prodigy_prepares_at_upkeep_and_soul_tether_makes_a_heartwood() {
    use crate::support::play::{cast_card, settle};
    use managym::flow::turn::StepKind;
    let (mut s, prodigy) = unprepared_upkeep_creature("Woodwork Prodigy");
    let tether = through_upkeep(&mut s, prodigy, "Soul Tether").expect("upkeep prepares it");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, tether);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartwood Token").len(),
        1
    );
    assert!(is_unprepared(&s, prodigy));
}
