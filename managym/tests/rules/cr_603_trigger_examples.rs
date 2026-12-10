use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, inject_ability, move_to_hand,
        response_priority_setup, until_end_of_turn, Scenario,
    },
    inspect::{card_of, permanent_of, tapped, zone_of},
    play::{
        activate, cast, cast_card, choose, flicker_permanent, play_land, resolve_top, settle,
        spend_colorless, tap_for_mana,
    },
};
use managym::state::ability::Actor;
use managym::state::card::SourceQuality;
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        ability::{
            Ability, Condition, DamageKind, DamageRecipientFilter, DelayedEvent, Effect,
            EffectValue, ObjectClause, ObjectSelector, Per, PlayerSelector, TargetSpec,
            TriggerCondition, TriggerSubject, TurnStep,
        },
        card::{
            ActivatedAbilityDefinition, AdditionalTriggers, CardType, StaticAbility, StaticScope,
        },
        effect::Modification,
        game_object::{ObjectId, PermanentId, Target},
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

fn watch(s: &mut Scenario, source: PermanentId, condition: TriggerCondition) {
    gain_on(s, source, condition, 1);
}

fn gain_on(s: &mut Scenario, source: PermanentId, condition: TriggerCondition, life: i32) {
    let card = card_of(s, source);
    inject_ability(
        s,
        card,
        Ability::Triggered {
            condition,
            intervening_if: None,
            program: vec![Effect::gain_life(life)].into(),
        },
    );
}

fn source_deals_damage(kind: DamageKind) -> TriggerCondition {
    TriggerCondition::DealsDamage {
        kind,
        source: TriggerSubject::This,
        to: DamageRecipientFilter::Any,
        per: Per::Batch,
        min_amount: None,
    }
}

/// One occurrence worth 10 life, and one worth the damage it saw.
fn count_source_damage(s: &mut Scenario, source: PermanentId, kind: DamageKind) {
    gain_on(s, source, source_deals_damage(kind), 10);
    let card = card_of(s, source);
    inject_ability(
        s,
        card,
        Ability::Triggered {
            condition: source_deals_damage(kind),
            intervening_if: None,
            program: vec![Effect::gain_life(EffectValue::TriggeringAmount)].into(),
        },
    );
}

/// CR 603.2c: one simultaneous damage event triggers a source's "deals damage"
/// ability once, and its amount is all that source dealt (CR 120.2).
#[test]
fn cr_603_2c_source_damage_to_two_recipients_triggers_once_with_the_total() {
    for (amount, life) in [(2, [32, 18]), (0, [20, 20])] {
        let mut s = five_color_setup(&["Gray Ogre"]);
        let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = card_of(&s, source);
        s.game_mut().state[card].activated_abilities = vec![ActivatedAbilityDefinition {
            effects: vec![Effect::deal_damage(
                amount,
                ObjectSelector::Players(PlayerSelector::EachPlayer),
            )],
            ..Default::default()
        }];
        count_source_damage(&mut s, source, DamageKind::Any);
        activate(&mut s, source, 0);
        settle(&mut s);
        // 20 - 2 damage + 10 once + 4 dealt in all.
        s.assert_life(0, life[0]);
        s.assert_life(1, life[1]);
    }
}

#[test]
fn cr_603_2c_double_blocked_source_triggers_once_with_its_combat_damage() {
    let mut s = five_color_setup(&["Boggart Brute", "Llanowar Elves"]);
    let brute = s.force_permanent_on_battlefield(0, "Boggart Brute");
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    count_source_damage(&mut s, brute, DamageKind::Combat);
    clear_summoning_sickness(&mut s, brute);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    s.assert_life(0, 33);
}

fn destroy_permanent_types(s: &mut Scenario, card_types_any: Vec<CardType>) {
    let spell = move_to_hand(s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::destroy(ObjectSelector::each(
        ObjectClause::permanent(CardPredicate {
            card_types_any,
            ..Default::default()
        }),
    ))]
    .into();
    cast_card(s, spell);
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn cr_603_2c_each_land_destroyed_in_the_batch_triggers() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        artifact,
        TriggerCondition::dies(TriggerSubject::any(CardPredicate {
            card_type: Some(CardType::Land),
            ..Default::default()
        })),
    );
    let lands = [
        s.force_permanent_on_battlefield(0, "Forest"),
        s.force_permanent_on_battlefield(1, "Island"),
        s.force_permanent_on_battlefield(1, "Swamp"),
    ]
    .map(|land| card_of(&s, land));

    destroy_permanent_types(&mut s, vec![CardType::Land]);
    for card in lands {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    settle(&mut s);
    s.assert_life(0, 23);
}

fn tap_spell(s: &mut Scenario, name: &str, source: PermanentId, tap: bool) {
    let spell = move_to_hand(s, name);
    let target = ObjectSelector::target(TargetSpec::creature());
    s.game_mut().state[spell].spell_effects = vec![if tap {
        Effect::tap(target)
    } else {
        Effect::untap(target)
    }]
    .into();
    cast_card(s, spell);
    assert!(s.choose_target(Target::Permanent(source)));
    resolve_top(s);
}

#[test]
fn cr_603_2e_entering_tapped_is_not_becoming_tapped() {
    let mut s = five_color_setup(&["Sol Ring", "Scoured Barrens"]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        watcher,
        TriggerCondition::BecomesTapped {
            subject: TriggerSubject::any(CardPredicate::default()),
            toward: None,
            per: managym::state::ability::Per::Object,
            first_this_turn: false,
        },
    );
    let land = play_land(&mut s, "Scoured Barrens");
    assert!(tapped(&s, land));
    settle(&mut s);
    // Scoured Barrens itself grants one life on entry.
    s.assert_life(0, 21);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!tapped(&s, land));
    s.allow_priority_floats();
    tap_for_mana(&mut s, land);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn cr_603_2g_prevented_damage_does_not_trigger() {
    use crate::support::game::player_effect;
    use managym::state::effect::EffectDuration;

    for protected in [false, true] {
        let mut s = five_color_setup(&["Gray Ogre"]);
        let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = card_of(&s, source);
        s.game_mut().state[card].activated_abilities = vec![ActivatedAbilityDefinition {
            effects: vec![Effect::deal_damage(
                1,
                ObjectSelector::Players(PlayerSelector::EachOpponent),
            )],
            ..Default::default()
        }];
        watch(&mut s, source, source_deals_damage(DamageKind::Any));
        if protected {
            player_effect(
                &mut s,
                1,
                Modification::GrantStatic(Box::new(StaticAbility::Protection(
                    SourceQuality::Everything,
                ))),
                EffectDuration::EndOfTurn,
            );
        }
        activate(&mut s, source, 0);
        settle(&mut s);
        s.assert_life(0, if protected { 20 } else { 21 });
        s.assert_life(1, if protected { 20 } else { 19 });
    }
}

#[test]
fn cr_603_6b_entry_uses_continuous_types_and_abilities() {
    let mut animate = five_color_setup(&["Sol Ring", "Forest"]);
    let watcher = animate.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut animate,
        watcher,
        TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::any(CardPredicate::creature()),
            per: managym::state::ability::Per::Object,
        },
    );
    let source = card_of(&animate, watcher);
    animate.game_mut().state[source]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            }),
            None,
            vec![
                Modification::BecomeCreature,
                Modification::SetBasePt {
                    power: Some(2.into()),
                    toughness: Some(2.into()),
                },
            ],
        ));
    let land = play_land(&mut animate, "Forest");
    assert!(animate.game().characteristics(land).is_creature());
    settle(&mut animate);
    animate.assert_life(0, 21);

    for suppress in [false, true] {
        let mut s = five_color_setup(&["Sol Ring", "Helpful Hunter"]);
        if suppress {
            let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
            let source = card_of(&s, artifact);
            s.game_mut().state[source]
                .statics
                .push(StaticAbility::continuous(
                    StaticScope::all(CardPredicate::creature()),
                    None,
                    vec![Modification::LoseAllAbilities],
                ));
        }
        let hunter = cast(&mut s, "Helpful Hunter");
        settle(&mut s);
        assert!(permanent_of(&s, hunter).is_some());
        s.assert_zone_size(0, ZoneType::Hand, usize::from(!suppress));
    }
}

fn install_delayed_activation(
    s: &mut Scenario,
    source: PermanentId,
    event: DelayedEvent,
    effects: Vec<Effect>,
) {
    let card = card_of(s, source);
    s.game_mut().state[card].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: vec![Effect::when_next(event, ObjectSelector::This, effects)],
        ..Default::default()
    }];
    activate(s, source, 0);
}

#[test]
fn cr_603_7a_delayed_leave_cannot_see_departure_before_creation() {
    let mut s = five_color_setup(&["Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    install_delayed_activation(
        &mut s,
        ogre,
        DelayedEvent::Whenever(Box::new(TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::This,
            to: None,
        })),
        vec![Effect::gain_life(1)],
    );

    let mut after_creation = s.clone();
    for departed_before_creation in [true, false] {
        let branch = if departed_before_creation {
            &mut s
        } else {
            &mut after_creation
        };
        if !departed_before_creation {
            resolve_top(branch);
        }
        cast(branch, "Unsummon");
        assert!(branch.choose_target(Target::Permanent(ogre)));
        settle(branch);
        assert_eq!(zone_of(branch, card), Some(ZoneType::Hand));
        branch.assert_life(0, if departed_before_creation { 20 } else { 21 });
    }
}

#[test]
fn cr_603_7a_delayed_untap_waits_for_a_later_untap() {
    let mut s = five_color_setup(&["Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    install_delayed_activation(
        &mut s,
        ogre,
        DelayedEvent::Whenever(Box::new(TriggerCondition::BecomesUntapped {
            subject: TriggerSubject::This,
        })),
        vec![Effect::gain_life(1)],
    );

    tap_spell(&mut s, "Unsummon", ogre, false);
    assert!(!tapped(&s, ogre));
    settle(&mut s);
    s.assert_life(0, 20);
    tap_spell(&mut s, "Unsummon", ogre, true);
    assert!(tapped(&s, ogre));
    tap_spell(&mut s, "Unsummon", ogre, false);
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_603_7c_delayed_exile_tracks_an_object_across_type_changes_only() {
    let mut s = five_color_setup(&["Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    install_delayed_activation(
        &mut s,
        ogre,
        DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::End,
            Actor::AnyPlayer,
        ))),
        vec![Effect::exile(ObjectSelector::Remembered)],
    );
    settle(&mut s);

    let mut returned = s.clone();
    cast(&mut returned, "Unsummon");
    assert!(returned.choose_target(Target::Permanent(ogre)));
    settle(&mut returned);
    cast_card(&mut returned, card);
    settle(&mut returned);
    assert_ne!(permanent_of(&returned, card), Some(ogre));
    returned.advance_to_active_step(0, StepKind::End);
    settle(&mut returned);
    assert_eq!(zone_of(&returned, card), Some(ZoneType::Battlefield));

    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    assert!(!s.game().characteristics(ogre).is_creature());
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn cr_603_10a_dying_artifact_sees_both_creatures_die() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring", "Gray Ogre", "Bear Cub"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        artifact,
        TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let objects = [artifact, ogre, bear].map(|id| card_of(&s, id));
    destroy_permanent_types(
        &mut s,
        vec![
            CardType::Artifact,
            CardType::Creature,
            CardType::Enchantment,
        ],
    );
    for card in objects {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness() {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::ability::{
        CompareOp, Condition, EffectValue, PlayerQuantity, PlayerSelector,
    };

    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, artifact);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                CompareOp::Eq,
                0,
            )),
            program: vec![Effect::draw_cards(1.into())].into(),
        },
    );
    let forest = move_to_hand(&mut s, "Forest");
    let mut discard = s.clone();

    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    s.assert_zone_size(0, ZoneType::Hand, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    s.assert_zone_size(0, ZoneType::Hand, 1);
    assert!(s.game().state.stack_objects.is_empty());

    let spell = force_new_card_in_hand(&mut discard, 0, "Day of Judgment");
    discard.game_mut().state[spell].spell_effects = vec![
        Effect::DiscardHand {
            who: PlayerSelector::You,
        },
        Effect::draw_cards(ObjectSelector::CardsThisWay.count()),
    ]
    .into();
    cast_card(&mut discard, spell);
    spend_colorless(&mut discard);
    discard.assert_zone_size(0, ZoneType::Hand, 1);
    assert_eq!(discard.game().state.stack_objects.len(), 1);
    resolve_top(&mut discard);
    assert_eq!(zone_of(&discard, forest), Some(ZoneType::Graveyard));
    discard.assert_zone_size(0, ZoneType::Hand, 1);
    assert_eq!(discard.game().state.stack_objects.len(), 1);
    resolve_top(&mut discard);
    discard.assert_zone_size(0, ZoneType::Hand, 2);
    assert!(discard.game().state.stack_objects.is_empty());
}

#[test]
fn cr_603_3b_entry_occurrences_keep_source_and_ability_order() {
    use managym::state::{ability::Per, game_object::PlayerId};

    let mut s = response_priority_setup(&["Helpful Hunter", "Impact Tremors", "Rampaging Baloths"]);
    let tremors = s.force_permanent_on_battlefield(0, "Impact Tremors");
    let observer = card_of(&s, tremors);
    let baloths = s.force_permanent_on_battlefield(0, "Rampaging Baloths");
    let landfall = card_of(&s, baloths);
    let hunter = move_to_hand(&mut s, "Helpful Hunter");
    s.game_mut().state[hunter]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::This,
            None,
            vec![Modification::AddTypes(vec![CardType::Land])],
        ));
    // The Hunter's printed slot and its once-per-turn slot both see its entry.
    inject_ability(
        &mut s,
        hunter,
        Ability::Triggered {
            condition: TriggerCondition::OnceEachTurn {
                condition: Box::new(TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::any(CardPredicate::creature()),
                    per: Per::Object,
                }),
            },
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    let entrant = s.game_mut().move_object(hunter, ZoneType::Battlefield);
    let pending = &s.game().state.pending_triggers;
    let mut expected = [(entrant, 0), (entrant, 1), (observer, 0), (landfall, 0)];
    expected.sort();
    assert_eq!(
        pending
            .iter()
            .map(|t| (t.source_object().unwrap(), t.ability_index))
            .collect::<Vec<_>>(),
        expected
    );
    let offers: Vec<_> = pending
        .iter()
        .map(|t| Action::ChooseTrigger {
            player: PlayerId(0),
            trigger_id: t.id,
        })
        .collect();
    s.pass_priority();
    assert_eq!(s.action_space().actions, offers);
}

#[test]
fn cr_603_6b_land_uses_type_granted_by_simultaneous_entrant() {
    use crate::support::game::plant_in_graveyard;

    let mut s = response_priority_setup(&["Sol Ring", "Splendid Reclamation"]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        watcher,
        TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::any(CardPredicate {
                card_type: Some(CardType::Land),
                ..CardPredicate::subtype("Forest")
            }),
            per: managym::state::ability::Per::Object,
        },
    );
    let island = plant_in_graveyard(&mut s, 0, "Island");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    s.game_mut().state[forest]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate::card_type(CardType::Land)),
            None,
            vec![Modification::AddSubtypes(vec!["Forest".into()])],
        ));

    cast(&mut s, "Splendid Reclamation");
    settle(&mut s);
    let island = permanent_of(&s, island).expect("Island returned");
    assert!(s.game().characteristics(island).has_subtype("Forest"));
    s.assert_life(0, 22);
}

#[test]
fn cr_603_7b_return_with_a_counter_happens_at_the_next_end_step_only() {
    use crate::support::inspect::counters;

    let mut s = response_priority_setup(&["Otherworldly Journey", "Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Otherworldly Journey");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    let returned = permanent_of(&s, card).expect("returned at the first end step");
    assert_ne!(returned, ogre);
    assert_eq!(counters(&s, returned), 1);

    s.set_player_mana_pool(0, "U");
    flicker_permanent(&mut s, returned);
    let replayed = permanent_of(&s, card).expect("flickered creature");
    assert_ne!(replayed, returned);
    s.advance_to_active_step(1, StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(counters(&s, replayed), 0);
}

#[test]
fn cr_603_10a_sacrifice_during_resolution_queues_the_departed_sources_trigger() {
    use managym::state::{
        ability::PaymentCost, card::SacrificeCost, game_object::PlayerId, stack_object::StackObject,
    };

    let mut s = response_priority_setup(&["Sol Ring", "Gray Ogre", "Unsummon"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let card = card_of(&s, artifact);
    watch(
        &mut s,
        artifact,
        TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::This,
            to: None,
        },
    );
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim = card_of(&s, ogre);
    let spell = move_to_hand(&mut s, "Unsummon");
    s.game_mut().state[spell].spell_effects = vec![Effect::OptionalPayment {
        cost: PaymentCost::Sacrifice(SacrificeCost {
            count: 1,
            predicate: CardPredicate::card_type(CardType::Artifact),
            another: false,
            attached_to_source: false,
        }),
        if_paid: vec![Effect::destroy(ObjectSelector::target(
            TargetSpec::creature(),
        ))],
        if_declined: vec![],
    }]
    .into();

    cast_card(&mut s, spell);
    resolve_top(&mut s);
    crate::support::play::select_card(&mut s, card);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Graveyard));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(trigger)] if trigger.controller == PlayerId(0)
    ));
    s.assert_life(0, 20);
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_603_6a_entrant_sees_a_permanent_moved_earlier_in_the_same_event() {
    use crate::support::game::plant_in_graveyard;
    use managym::flow::event::GameEvent;

    let mut s = response_priority_setup(&["Rise of the Dark Realms", "Gray Ogre", "Hill Giant"]);
    let earlier = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let watcher = plant_in_graveyard(&mut s, 0, "Hill Giant");
    inject_ability(
        &mut s,
        watcher,
        Ability::when_enters(
            TriggerSubject::another_you_control(CardPredicate::card_type(CardType::Creature)),
            vec![Effect::gain_life(1)],
        ),
    );
    cast(&mut s, "Rise of the Dark Realms");
    resolve_top(&mut s);
    let arrivals: Vec<_> = s
        .game()
        .state
        .events
        .iter()
        .filter_map(|event| match event {
            GameEvent::CardMoved {
                departed,
                from: Some(ZoneType::Graveyard),
                to: ZoneType::Battlefield,
                ..
            } => *departed,
            _ => None,
        })
        .collect();
    assert_eq!(arrivals, [earlier, watcher]);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    s.assert_life(0, 21);
}

/// Makes `card` double the triggers of everything its controller controls
/// while `condition` holds.
fn double_triggers_you_control(s: &mut Scenario, card: ObjectId, condition: Option<Condition>) {
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
            condition,
            ..AdditionalTriggers::of(StaticScope::you_control(CardPredicate::default()))
        }));
}

#[test]
fn cr_603_6c_death_and_graveyard_arrival_use_different_trigger_snapshots() {
    use managym::state::ability::Actor;

    let mut s = five_color_setup(&[
        "Day of Judgment",
        "Wedding Announcement",
        "Sol Ring",
        "Bear Cub",
    ]);
    let watcher = s.force_permanent_on_battlefield(0, "Wedding Announcement");
    let doubler = s.force_permanent_on_battlefield(0, "Sol Ring");
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let [doubler, cub] = [doubler, cub].map(|id| card_of(&s, id));
    gain_on(
        &mut s,
        watcher,
        TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
        1,
    );
    gain_on(
        &mut s,
        watcher,
        TriggerCondition::PutIntoGraveyard {
            whose: Actor::You,
            predicate: CardPredicate::creature(),
            except_from: None,
            per: managym::state::ability::Per::Object,
        },
        10,
    );
    double_triggers_you_control(&mut s, doubler, None);
    destroy_permanent_types(&mut s, vec![CardType::Artifact, CardType::Creature]);
    for card in [doubler, cub] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    settle(&mut s);
    // The doubler sees the death but is gone when the creature card arrives.
    s.assert_life(0, 32);
}

#[test]
fn cr_603_10a_doubler_dying_in_the_batch_still_doubles_dies_triggers() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring", "Gray Ogre", "Bear Cub"]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        watcher,
        TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
    );
    let doubler = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, doubler);
    double_triggers_you_control(&mut s, card, None);
    s.force_permanent_on_battlefield(1, "Bear Cub");
    destroy_permanent_types(&mut s, vec![CardType::Creature]);
    settle(&mut s);
    s.assert_life(0, 24);
}

#[test]
fn cr_603_10a_two_departing_doublers_triple_but_once_each_turn_stays_once() {
    let mut s = five_color_setup(&[
        "Day of Judgment",
        "Sol Ring",
        "Gray Ogre",
        "Hill Giant",
        "Bear Cub",
    ]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    let dies = || TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature()));
    gain_on(&mut s, watcher, dies(), 1);
    gain_on(
        &mut s,
        watcher,
        TriggerCondition::OnceEachTurn {
            condition: Box::new(dies()),
        },
        10,
    );
    for name in ["Gray Ogre", "Hill Giant"] {
        let doubler = s.force_permanent_on_battlefield(0, name);
        let card = card_of(&s, doubler);
        double_triggers_you_control(&mut s, card, None);
    }
    destroy_permanent_types(&mut s, vec![CardType::Creature]);
    settle(&mut s);
    s.assert_life(0, 20 + 2 * 3 + 10);
}

#[test]
fn cr_603_10a_doubler_without_abilities_before_the_batch_does_not_double() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring", "Gray Ogre", "Bear Cub"]);
    let watcher = s.force_permanent_on_battlefield(0, "Forest");
    watch(
        &mut s,
        watcher,
        TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
    );
    let doubler = s.force_permanent_on_battlefield(0, "Sol Ring");
    let card = card_of(&s, doubler);
    double_triggers_you_control(&mut s, card, None);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let suppressor = s.force_permanent_on_battlefield(1, "Bear Cub");
    let card = card_of(&s, suppressor);
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate::card_type(CardType::Artifact)),
            None,
            vec![Modification::LoseAllAbilities],
        ));
    destroy_permanent_types(&mut s, vec![CardType::Creature]);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert!(permanent_of(&s, card_of(&s, doubler)).is_some());
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn cr_603_10a_doubler_leaving_the_graveyard_doubles_entries_but_not_departures() {
    use crate::support::game::plant_in_graveyard;
    use managym::state::ability::{Actor, Per};

    let mut s = response_priority_setup(&[
        "Rise of the Dark Realms",
        "Sol Ring",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    gain_on(
        &mut s,
        watcher,
        TriggerCondition::LeavesGraveyard {
            whose: Actor::You,
            predicate: CardPredicate::default(),
            per: Per::Object,
        },
        1,
    );
    let watcher_card = card_of(&s, watcher);
    inject_ability(
        &mut s,
        watcher_card,
        Ability::when_enters(
            TriggerSubject::any(CardPredicate::creature()),
            vec![Effect::gain_life(10)],
        ),
    );
    let doubler = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    double_triggers_you_control(&mut s, doubler, None);
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    cast(&mut s, "Rise of the Dark Realms");
    settle(&mut s);
    s.assert_life(0, 20 + 2 + 2 * 2 * 10);
}

#[test]
fn cr_603_10a_doubler_condition_is_read_before_the_batch() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring", "Gray Ogre", "Bear Cub"]);
    let watcher = s.force_permanent_on_battlefield(0, "Forest");
    watch(
        &mut s,
        watcher,
        TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
    );
    let doubler = s.force_permanent_on_battlefield(0, "Sol Ring");
    let card = card_of(&s, doubler);
    double_triggers_you_control(
        &mut s,
        card,
        Some(Condition::ControlsDistinctNamesAtLeast {
            count: 1,
            predicate: CardPredicate::creature(),
        }),
    );
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Bear Cub");
    destroy_permanent_types(&mut s, vec![CardType::Creature]);
    settle(&mut s);
    s.assert_life(0, 24);
}

#[test]
fn cr_603_2c_enter_batch_triggers_once_and_respects_suppression() {
    use managym::state::{
        ability::{Per, TriggerCondition, TriggerSubject},
        card::StaticAbility,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&[
        "Sol Ring",
        "Rise of the Dark Realms",
        "Gray Ogre",
        "Bear Cub",
    ]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        watcher,
        TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            per: Per::Batch,
        },
    );
    crate::support::game::move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    crate::support::game::move_from_library(&mut s, 0, "Bear Cub", ZoneType::Graveyard);

    let mut suppressed = s.clone();
    let watcher_card = card_of(&suppressed, watcher);
    suppressed.game_mut().state[watcher_card]
        .statics
        .push(StaticAbility::SuppressEntersTriggers(
            CardPredicate::creature(),
        ));
    suppressed.game_mut().scenario_refresh_priority().unwrap();

    // Two creatures enter simultaneously: batch trigger fires ONCE (+1 life, not +2).
    cast(&mut s, "Rise of the Dark Realms");
    settle(&mut s);
    s.assert_life(0, 21);

    // When all entering creatures are suppressed by SuppressEntersTriggers, batch trigger does not fire.
    cast(&mut suppressed, "Rise of the Dark Realms");
    settle(&mut suppressed);
    suppressed.assert_life(0, 20);
}
