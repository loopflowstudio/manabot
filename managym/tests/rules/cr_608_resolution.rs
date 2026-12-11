//! Directed resolution boundaries, with explicit proposals for known gaps.
//! Synthetic effects isolate rules obligations without changing card admission.

use managym::state::ability::{InlineTrigger, Program, TriggerCarrier};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::{
        trigger::{PendingTrigger, TriggerId},
        turn::StepKind,
    },
    state::{
        ability::{Effect, EffectValue, ObjectSelector, PlayerSelector, TargetSpec},
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::{AbilitySource, ObjectId, PlayerId},
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

use crate::support::inspect::{now, zone_of};
use crate::support::{
    game::*,
    play::{flicker_permanent, select_card},
};

fn queue_effects(s: &mut Scenario, source: ObjectId, effects: Vec<Effect>) {
    let source_ref = s.game().state.live(now(s, source));
    s.game_mut().state.pending_triggers.push(PendingTrigger {
        inline: Some(Box::new(InlineTrigger::new(
            TriggerCarrier::Delayed,
            effects,
        ))),
        ..PendingTrigger::new(
            TriggerId(0),
            PlayerId(0),
            AbilitySource::new(source, source_ref),
            0,
        )
    });
}

/// CR 608.2c/d, 704.4: no priority or life-loss SBA between instructions,
/// even while the resolving frame waits for the controller's choice.
#[test]
fn cr_704_4_sba_waits_for_suspended_resolution_to_finish() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Mountain", 40)]),
        608_704,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[source].as_ref().unwrap().object;
    s.game_mut().state.players[0].life = 1;
    queue_effects(
        &mut s,
        object,
        vec![
            Effect::deal_damage(1, ObjectSelector::you()),
            Effect::ChooseOne {
                options: vec![vec![Effect::gain_life(2)], vec![Effect::gain_life(3)]],
            },
        ],
    );
    s.pass_priority(); // place the trigger
    let id = s.game().state.stack_objects[0].id();
    s.pass_priority();
    s.pass_priority(); // resolve to the choice
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(trigger)] if trigger.id == id
    ));
    assert_eq!(s.game().state.players[0].life, 0);
    assert!(s.game().state.loss(0).is_none());
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    let choice = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::ChooseMode { mode: 0, .. }))
        .expect("resolution choice");
    s.step_action(choice);
    assert_eq!(s.game().state.players[0].life, 2);
    assert!(s.game().state.loss(0).is_none());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 725.1b: an activated ability ending the turn clears itself and the
/// spell beneath it. The spell goes to exile without resolving.
#[test]
fn cr_608_activated_end_the_turn_clears_the_stack() {
    use crate::support::play::{activate, cast, resolve_top};
    use managym::state::{game_object::Target, player::ManaPayment};

    let mut s = five_color_setup(&["Sundial of the Infinite", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let sundial = s.force_permanent_on_battlefield(0, "Sundial of the Infinite");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    activate(&mut s, sundial, 0);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::Spell(_), StackObject::ActivatedAbility(_)]
    ));
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert_eq!(s.life(1), 20);
}

/// CR 115.10b, 603.5: "you may" is a choice on resolution, not a target
/// or a reason to discard the trigger before the response window.
#[test]
fn cr_603_5_optional_draw_is_chosen_at_resolution() {
    let mut s = Scenario::new(
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        deck(&[("Mountain", 40)]),
        608_603,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[source].as_ref().unwrap().object;
    queue_effects(&mut s, object, vec![Effect::discard_draw(1, 1)]);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    s.pass_priority();
    s.pass_priority();
    let decline = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::Decline { .. }))
        .expect("may decline at resolution");
    s.step_action(decline);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
    assert!(s.game().state.stack_objects.is_empty());
}

/// A verb over a `Chosen` selector suspends on the choice and then runs over
/// the chosen permanent alone: "tap a creature you control" taps the one
/// selected and leaves the other untapped.
#[test]
fn chosen_selector_offers_the_choice_for_any_verb() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        608_120,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_ne!(first, second);
    let permanents = &s.game().state.permanents;
    let source = permanents[first].as_ref().unwrap().object;
    let chosen = permanents[second].as_ref().unwrap().object;
    queue_effects(
        &mut s,
        source,
        vec![Effect::tap(ObjectSelector::chosen(
            CardPredicate::creature(),
        ))],
    );
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::Decline { .. })),
        "the choice is not optional"
    );
    select_card(&mut s, chosen);
    let permanents = &s.game().state.permanents;
    assert!(permanents[second].as_ref().unwrap().tapped);
    assert!(!permanents[first].as_ref().unwrap().tapped);
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 115.10a: choosing or affecting an object does not by itself target it.
#[test]
fn chosen_and_each_reach_creatures_with_targeting_protection() {
    use crate::support::{
        inspect::{card_of, counters, offered_targets, permanent},
        play::{cast, resolve_top},
    };
    use managym::state::{ability::ObjectClause, game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&["Gray Ogre", "Progenitus", "Lightning Bolt"]);
    let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let protected = s.force_permanent_on_battlefield(0, "Progenitus");
    let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for id in [own, opponent] {
        until_end_of_turn(
            &mut s,
            id,
            Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
        );
    }
    cast(&mut s, "Lightning Bolt");
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(own)));
    assert!(!targets.contains(&Target::Permanent(protected)));
    assert!(!targets.contains(&Target::Permanent(opponent)));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);

    let source = card_of(&s, own);
    let each = ObjectSelector::each(ObjectClause::creature_you_control());
    queue_effects(
        &mut s,
        source,
        vec![
            Effect::tap(ObjectSelector::chosen(CardPredicate::creature())),
            Effect::put_counters(each, CounterKind::PlusOnePlusOne, 1),
        ],
    );
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    let choices = &s.action_space().actions;
    assert!(choices
        .iter()
        .any(|action| matches!(action, Action::SelectCard { object, .. } if *object == source)));
    let picked = card_of(&s, protected);
    select_card(&mut s, picked);
    assert!(permanent(&s, protected).tapped);
    assert!(!permanent(&s, own).tapped);
    assert_eq!(counters(&s, own), 1);
    assert_eq!(counters(&s, protected), 1);
    assert_eq!(counters(&s, opponent), 0);
}

/// Stopping a nested counter choice ends that instruction's object binding.
#[test]
fn chosen_selector_is_released_after_stopping_counter_removal() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        608_123,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let source = s.game().state.permanents[first].as_ref().unwrap().object;
    let other = s.game().state.permanents[second].as_ref().unwrap().object;
    queue_effects(
        &mut s,
        source,
        vec![
            Effect::put_counters(
                ObjectSelector::This,
                managym::state::permanent::CounterKind::PlusOnePlusOne,
                1,
            ),
            Effect::remove_counters(ObjectSelector::chosen(CardPredicate::creature()), 1, true),
            Effect::tap(ObjectSelector::chosen(CardPredicate::creature())),
        ],
    );
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, source);
    let stop = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::ChooseMode { mode: 1, .. }))
        .expect("stop removing counters");
    s.step_action(stop);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, other);
    assert!(!s.game().state.permanents[first].as_ref().unwrap().tapped);
    assert!(s.game().state.permanents[second].as_ref().unwrap().tapped);
    assert!(s.game().state.stack_objects.is_empty());
}

/// An instruction with no eligible choice does nothing, including clearing
/// the prior move result before a following "if you do" reads it.
#[test]
fn chosen_selector_without_candidates_does_not_reuse_a_previous_move() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        608_121,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[source].as_ref().unwrap().object;
    let life = s.game().state.players[0].life;
    queue_effects(
        &mut s,
        object,
        vec![
            Effect::exile(ObjectSelector::This),
            Effect::exile(ObjectSelector::chosen(CardPredicate::creature())),
            Effect::if_you_do(vec![Effect::gain_life(5)]),
        ],
    );
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, object), Some(ZoneType::Exile));
    assert_eq!(s.game().state.players[0].life, life);
    assert!(s.game().state.stack_objects.is_empty());
}

/// Sacrifice consumes the preceding move's objects before replacing its result.
#[test]
fn moved_selector_sacrifices_the_returned_permanent() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        608_124,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = s.game().state.permanents[source].as_ref().unwrap().object;
    let life = s.game().state.players[0].life;
    queue_effects(
        &mut s,
        object,
        vec![
            Effect::exile(ObjectSelector::This),
            Effect::put_onto_battlefield(ObjectSelector::Moved, false),
            Effect::Sacrifice {
                who: PlayerSelector::You,
                what: ObjectSelector::Moved,
                optional: false,
                exploit: false,
            },
            Effect::if_you_do(vec![Effect::gain_life(5)]),
        ],
    );
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.players[0].life, life + 5);
    assert!(s.game().state.stack_objects.is_empty());
}

/// Every land selected by one earthbend instruction becomes a creature;
/// the selector's cardinality must not silently turn the instruction off.
#[test]
fn each_selector_earthbends_every_selected_land() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        608_122,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let first = s.force_permanent_on_battlefield(0, "Mountain");
    let second = s.force_permanent_on_battlefield(0, "Mountain");
    assert_ne!(first, second);
    let source = s.game().state.permanents[first].as_ref().unwrap().object;
    queue_effects(
        &mut s,
        source,
        vec![Effect::Earthbend {
            count: EffectValue::Fixed(2),
            what: ObjectSelector::each_you_control(CardPredicate {
                card_type: Some(managym::state::card::CardType::Land),
                ..Default::default()
            }),
        }],
    );
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    for id in [first, second] {
        let view = s.game().characteristics(id);
        assert!(view.is_creature());
        assert_eq!(view.power, 2);
        assert_eq!(view.toughness, 2);
        assert!(view.keywords.has(Keyword::Haste));
    }
    assert!(s.game().state.stack_objects.is_empty());
}

/// CR 608.2b: target legality is checked as resolution starts, not again
/// after each instruction changes the target's characteristics.
#[test]
fn audit_target_gaining_hexproof_during_resolution_is_still_affected() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck_of("Mountain", "Gray Ogre"),
        608_115,
    );
    s.advance_to_active_step(0, StepKind::Main);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = s.game().state.permanents[source].as_ref().unwrap().object;
    queue_effects(
        &mut s,
        object,
        vec![
            Effect::until_end_of_turn(
                ObjectSelector::target(TargetSpec::creature()),
                Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
            ),
            Effect::deal_damage(1, ObjectSelector::target(TargetSpec::creature())),
        ],
    );
    s.pass_priority();
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(victim)));
    s.pass_priority();
    s.pass_priority();
    assert!(s
        .game()
        .characteristics(victim)
        .keywords
        .has(Keyword::Hexproof));
    assert_eq!(
        s.game().state.permanents[victim].as_ref().unwrap().damage,
        1
    );
}

#[test]
fn cr_608_2d_cannot_choose_to_sacrifice_without_a_creature() {
    use crate::support::{
        inspect::card_of,
        play::{cast_card, choose, resolve_top, spend_colorless},
    };
    use managym::state::ability::Condition;

    for has_creature in [false, true] {
        let mut s = five_color_setup(&["Gray Ogre", "Day of Judgment"]);
        let sacrifice = has_creature.then(|| {
            let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
            card_of(&s, creature)
        });
        let spell = move_to_hand(&mut s, "Day of Judgment");
        s.game_mut().state[spell].spell_effects = vec![
            Effect::may_sacrifice(CardPredicate::creature(), false),
            Effect::If {
                condition: Box::new(Condition::Moved),
                then: vec![],
                otherwise: vec![Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(4),
                }],
            },
        ]
        .into();
        s.game_mut().skip_trivial = false;
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        if let Some(card) = sacrifice {
            let mut pay = s.clone();
            select_card(&mut pay, card);
            pay.assert_life(0, 20);
            assert_eq!(zone_of(&pay, card), Some(ZoneType::Graveyard));
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        }
        s.assert_life(0, 16);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(s.game().state.stack_objects.is_empty());
    }
}

#[test]
fn cr_608_2j_a_white_black_creature_is_black_and_not_nonblack() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, until_end_of_turn},
        inspect::{card_of, zone_of},
        play::{cast_card, settle, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        effect::Modification,
        mana::Color,
        predicate::CardPredicate,
        zone::ZoneType,
    };
    let mut s = five_color_setup(&["Day of Judgment", "Runeclaw Bear"]);
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let card = card_of(&s, bear);
    until_end_of_turn(
        &mut s,
        bear,
        Modification::SetColors([Color::White, Color::Black].into()),
    );
    let spell = move_to_hand(&mut s, "Day of Judgment");
    for (predicate, expected_zone) in [
        (
            CardPredicate {
                colors_any: vec![Color::Black],
                ..CardPredicate::creature()
            },
            ZoneType::Graveyard,
        ),
        (
            CardPredicate::creature().and_not(CardPredicate {
                colors_any: vec![Color::Black],
                ..Default::default()
            }),
            ZoneType::Battlefield,
        ),
    ] {
        let mut branch = s.clone();
        branch.game_mut().state[spell].spell_effects = vec![Effect::destroy(ObjectSelector::each(
            ObjectClause::permanent(predicate),
        ))]
        .into();
        cast_card(&mut branch, spell);
        spend_colorless(&mut branch);
        settle(&mut branch);
        assert_eq!(zone_of(&branch, card), Some(expected_zone));
    }
}

#[test]
fn cr_608_2h_entry_trigger_reads_current_or_last_known_toughness() {
    use crate::support::{
        inspect::{card_of, permanent_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::ability::{Ability, Aggregate, ObjectProperty, TriggerSubject};

    let mut s = response_priority_setup(&["Sol Ring", "Gray Ogre", "Giant Growth", "Unsummon"]);
    let source = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, source);
    inject_ability(
        &mut s,
        source,
        Ability::when_enters(
            TriggerSubject::another_you_control(CardPredicate::creature()),
            vec![Effect::gain_life(
                ObjectSelector::Triggering.property(ObjectProperty::Toughness, Aggregate::Sum),
            )],
        ),
    );
    let card = cast(&mut s, "Gray Ogre");
    resolve_top(&mut s);
    let ogre = permanent_of(&s, card).expect("Gray Ogre entered");
    assert_eq!(s.game().state.stack_objects.len(), 1);

    cast(&mut s, "Giant Growth");
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(ogre).toughness, 5);

    let mut live = s.clone();
    settle(&mut live);
    live.assert_life(0, 25);

    flicker_permanent(&mut s, ogre);
    let returned = permanent_of(&s, card).expect("Gray Ogre returned");
    assert_ne!(returned, ogre);
    assert_eq!(s.game().characteristics(returned).toughness, 2);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    s.assert_life(0, 22);
    resolve_top(&mut s);
    s.assert_life(0, 27);
}

#[test]
fn cr_608_2c_declining_an_optional_mode_keeps_the_next_mode() {
    use crate::support::{
        inspect::top_spell,
        play::{cast_card, choose_mode, resolve_top},
    };
    use managym::{
        agent::action::ActionType,
        state::{ability::Modes, card::CardType},
    };

    let mut s = response_priority_setup(&["Opt", "Gray Ogre"]);
    let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = move_to_hand(&mut s, "Forest");
    let spell = move_to_hand(&mut s, "Opt");
    // Choose two: the land instruction offers a choice during resolution,
    // while the following pump affects every creature the caster controls.
    s.game_mut().state[spell].spell_effects = Program::Modes(Modes {
        modes: vec![
            vec![Effect::gain_life(1)],
            vec![Effect::SelectObjects {
                from: ObjectSelector::Zone(ZoneType::Hand),
                predicate: Box::new(CardPredicate::card_type(CardType::Land)),
                max_total_mana_value: None,
                exact_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 1,
                max: EffectValue::Fixed(1),
                may: true,
                distinct_names: false,
                random: false,
                effects: vec![Effect::move_to(
                    ObjectSelector::Selected,
                    ZoneType::Battlefield,
                )],
                if_declined: vec![],
                slot_per_color: false,
            }],
            Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                1,
                1,
                Keyword::Reach,
            ),
        ],
        min: 2,
        up_to: Some(EffectValue::Fixed(2)),
        ..Default::default()
    });
    cast_card(&mut s, spell);
    choose_mode(&mut s, 1);
    assert_eq!(top_spell(&s).chosen_modes, [1, 2]);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(creature).pt(), (2, 2));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
    let view = s.game().characteristics(creature);
    assert_eq!(view.pt(), (3, 3));
    assert!(view.keywords.has(Keyword::Reach));
    s.assert_life(0, 20);
}

#[test]
fn fumigate_destroys_cat_collector_before_gaining_life() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Fumigate", "Cat Collector"]);
    s.force_permanent_on_battlefield(0, "Cat Collector");
    cast(&mut s, "Fumigate");
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(0, 21);
    assert!(s
        .battlefield_permanents_named(0, "Cat Collector")
        .is_empty());
    assert!(s.battlefield_permanents_named(0, "Cat Token").is_empty());
}

#[test]
fn stab_is_exiled_before_dryad_militant_dies() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Stab", "Dryad Militant"]);
    s.game_mut().skip_trivial = false;
    let dryad = s.force_permanent_on_battlefield(1, "Dryad Militant");
    let dryad_card = card_of(&s, dryad);
    let stab = cast(&mut s, "Stab");
    assert!(s.choose_target(Target::Permanent(dryad)));
    settle(&mut s);
    assert_eq!(zone_of(&s, stab), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, dryad_card), Some(ZoneType::Graveyard));
}

#[test]
fn aetherize_returns_attacking_elenda_despite_hexproof_from_instants() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::{card_of, zone_of},
        play::{attack_with, cast_card, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Elenda, Saint of Dusk", "Aetherize"]);
    let elenda = s.force_permanent_on_battlefield(0, "Elenda, Saint of Dusk");
    let elenda_card = card_of(&s, elenda);
    clear_summoning_sickness(&mut s, elenda);
    let spell = force_new_card_in_hand(&mut s, 1, "Aetherize");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, elenda);
    s.advance_until(
        |s| s.action_space().player == Some(PlayerId(1)),
        "defender priority".into(),
    );
    s.set_player_mana_pool(1, "3U");
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, elenda_card), Some(ZoneType::Hand));
}

#[test]
fn joust_through_gains_no_life_if_unsummon_removes_its_only_target() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::{card_of, zone_of},
        play::{attack_with, cast, cast_card, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Joust Through", "Micromancer", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    let wizard = s.force_permanent_on_battlefield(0, "Micromancer");
    let wizard_card = card_of(&s, wizard);
    clear_summoning_sickness(&mut s, wizard);
    let joust = force_new_card_in_hand(&mut s, 1, "Joust Through");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, wizard);
    s.advance_until(
        |s| s.action_space().player == Some(PlayerId(1)),
        "defender priority".into(),
    );
    s.set_player_mana_pool(1, "W");
    cast_card(&mut s, joust);
    assert!(s.choose_target(Target::Permanent(wizard)));
    s.advance_until(
        |s| s.action_space().player == Some(PlayerId(0)),
        "attacker response priority".into(),
    );
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(wizard)));
    settle(&mut s);
    assert_eq!(zone_of(&s, wizard_card), Some(ZoneType::Hand));
    s.assert_life(1, 20);
}
