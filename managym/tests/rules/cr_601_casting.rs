use managym::{
    agent::action::ActionType,
    flow::turn::StepKind,
    state::{game_object::PlayerId, zone::ZoneType},
};

use crate::support::game::*;

/// CR 601.2 — A legal cast at sorcery speed becomes available in main phase.
#[test]
fn cr_601_2_cast_spell_available_when_cost_is_payable() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        61,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");

    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    s.assert_action_available(ActionType::PriorityCastSpell);
}

/// CR 601.2i and 608.3 — Cast spells go to stack, then resolve to battlefield.
#[test]
fn cr_601_2i_spell_moves_from_stack_to_battlefield_on_resolution() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        62,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");

    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    assert_eq!(s.zone_size(0, ZoneType::Stack), 1);

    s.pass_priority();
    s.pass_priority();

    assert_eq!(s.zone_size(0, ZoneType::Stack), 0);
    assert!(
        !s.battlefield_permanents_named(0, "Llanowar Elves")
            .is_empty(),
        "spell should resolve as a permanent"
    );
}

/// CR 117.1a / 307.1 — Sorcery-speed casting is unavailable during combat.
#[test]
fn cr_601_negative_no_sorcery_casting_during_combat() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Mountain", 40)]),
        63,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));

    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.assert_action_not_available(ActionType::PriorityCastSpell);
}

/// Negative: lands are played, not cast as spells.
#[test]
fn cr_601_negative_land_cards_are_not_cast_actions() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 64);

    s.advance_to_active_step(0, StepKind::Main);
    s.assert_action_not_available(ActionType::PriorityCastSpell);
}

/// CR 117.1a / 307.1 — Sorceries cannot be cast as responses on a nonempty stack.
#[test]
fn cr_601_sorcery_cannot_respond() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        68,
    );

    s.advance_to_active_step(0, StepKind::Main);
    s.force_card_in_hand(0, "Forest");
    s.force_card_in_hand(0, "Llanowar Elves");
    assert!(s.take_action_by_type(ActionType::PriorityPlayLand));
    assert!(s.take_action_by_type(ActionType::PriorityCastSpell));
    s.pass_priority();

    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.assert_action_not_available(ActionType::PriorityCastSpell);
}

#[test]
fn cr_601_2c_target_uniqueness_is_per_clause() {
    use crate::support::{
        inspect::{card_of, offered_targets, top_spell, zone_of},
        play::{cast_card, castable, settle, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetRequirement, TargetSpec},
        card::CardType,
        game_object::Target,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre", "Bear Cub"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::TargetClause {
        requirement: Box::new(TargetRequirement {
            min: 2,
            max: 2,
            ..TargetRequirement::one(TargetSpec::creature())
        }),
        effects: vec![Effect::tap(ObjectSelector::ClauseTarget(0))],
    }]
    .into();
    assert!(!castable(&mut s, spell));
    let other = s.force_permanent_on_battlefield(0, "Bear Cub");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(offered_targets(&s), [Target::Permanent(other)]);
    assert!(s.choose_target(Target::Permanent(other)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, ogre));
    assert!(crate::support::inspect::tapped(&s, other));

    let land = s.force_permanent_on_battlefield(0, "Forest");
    let land_card = card_of(&s, land);
    s.game_mut().state[land_card]
        .types
        .types
        .insert(CardType::Artifact);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = [CardType::Artifact, CardType::Land]
        .into_iter()
        .enumerate()
        .map(|(index, card_type)| Effect::TargetClause {
            requirement: Box::new(TargetRequirement::one(TargetSpec::permanent(
                CardPredicate {
                    card_type: Some(card_type),
                    ..Default::default()
                },
            ))),
            effects: vec![Effect::destroy(ObjectSelector::ClauseTarget(index))],
        })
        .collect::<Vec<_>>()
        .into();
    cast_card(&mut s, spell);
    for _ in 0..2 {
        assert!(s.choose_target(Target::Permanent(land)));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).answers.chosen, [Target::Permanent(land); 2]);
    settle(&mut s);
    assert_eq!(zone_of(&s, land_card), Some(ZoneType::Graveyard));
}

#[test]
fn cr_601_2h_altar_s_reap_keeps_thunderscape_familiar_discount() {
    use crate::support::{
        inspect::{can_cast, card_of, top_spell, zone_of},
        play::{cast_card, select_card, settle},
    };
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["Altar's Reap", "Thunderscape Familiar", "Gray Ogre"]);
    let reap = move_to_hand(&mut s, "Altar's Reap");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, reap));

    let familiar = s.force_permanent_on_battlefield(0, "Thunderscape Familiar");
    let sacrifice = card_of(&s, familiar);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, reap));
    cast_card(&mut s, reap);
    select_card(&mut s, sacrifice);
    assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, card_of(&s, ogre)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, reap), Some(ZoneType::Stack));
    assert_eq!(top_spell(&s).spent.amounts(), Mana::parse("B").mana);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
}

/// CR 601.2a–c: the card becomes the spell on the stack as it is announced,
/// and each choice is part of that spell from the moment it is made, so
/// both viewers read the announced X while targets are still being chosen.
#[test]
fn cr_601_2a_announced_spell_is_on_the_stack_with_its_choices() {
    use crate::support::inspect::{top_spell, zone_of};
    use crate::support::play::{cast, choose};
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::game::PendingChoice,
        state::stack_object::StackObject,
    };

    let mut s = five_color_setup(&["Goblin Negotiation", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = cast(&mut s, "Goblin Negotiation");
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::AnnounceX { .. })
    ));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    let entries = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter(|item| matches!(item, StackObject::Spell(entry) if entry.object == spell))
        .count();
    assert_eq!(entries, 1);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Hand));

    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 3, .. })
    });
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::ChooseTargets { .. })
    ));
    assert_eq!(top_spell(&s).x, 3);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        assert_eq!(observation.stack_objects.len(), 1);
        assert_eq!(observation.stack_objects[0].x, 3, "viewer {viewer:?}");
    }
}

#[test]
fn cr_601_2d_announced_division_survives_payment() {
    use crate::support::{
        inspect::top_spell,
        play::{cast, choose_mode, pay_rest, resolve_top},
    };
    use managym::{flow::game::PendingChoice, state::game_object::Target};

    let mut s = five_color_setup(&["Rolling Thunder", "Hill Giant"]);
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    s.set_player_mana_pool(0, "3R");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.allow_priority_floats();
    let targets = [Target::Player(PlayerId(1)), Target::Permanent(giant)];
    cast(&mut s, "Rolling Thunder");
    choose_mode(&mut s, 3);
    for target in targets {
        assert!(s.choose_target(target));
    }
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::DivideAmount { .. })
    ));
    choose_mode(&mut s, 2);
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::Pay { .. })
    ));
    let spell = top_spell(&s);
    assert_eq!(spell.x, 3);
    assert_eq!(spell.answers.chosen, targets);
    assert_eq!(spell.answers.clauses, [0, 0]);
    assert_eq!(spell.answers.divisions, [2, 1]);
    let frames = s.game().continuation_frames(PlayerId(0));
    let [stack, announcement] = frames.as_slice() else {
        panic!("expected the stack spell and its payment announcement");
    };
    assert_eq!(announcement.x, 3);
    assert_eq!(announcement.targets, stack.targets);
    assert_eq!(announcement.targets[0].division, 2);
    assert_eq!(announcement.targets[1].division, 1);
    assert!(!stack.effect_execution.is_empty());
    assert_eq!(announcement.effect_execution, stack.effect_execution);
    assert_eq!(
        announcement.effect_execution_references,
        stack.effect_execution_references
    );

    crate::support::play::tap_for_mana(&mut s, mountain);
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).answers.divisions, [2, 1]);
    resolve_top(&mut s);
    assert_eq!(s.game().state.players[1].life, 18);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 1);
}

#[test]
fn cr_601_2c_announced_mode_survives_payment() {
    use crate::support::{
        inspect::top_spell,
        play::{cast, choose_mode},
    };
    use managym::{flow::game::PendingChoice, state::game_object::Target};

    let mut s = five_color_setup(&["Abrade", "Sol Ring", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Mountain");
    s.set_player_mana_pool(0, "1");
    let artifact = s.force_permanent_on_battlefield(1, "Sol Ring");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    s.allow_priority_floats();
    cast(&mut s, "Abrade");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(artifact)));
    assert!(matches!(
        s.game().pending_choice,
        Some(PendingChoice::Pay { .. })
    ));
    assert_eq!(top_spell(&s).chosen_modes, [1]);
    assert_eq!(top_spell(&s).answers.chosen, [Target::Permanent(artifact)]);
    let frames = s.game().continuation_frames(PlayerId(0));
    let [stack, announcement] = frames.as_slice() else {
        panic!("expected the stack spell and its payment announcement");
    };
    assert_eq!(announcement.mode, Some(1));
    assert_eq!(announcement.targets, stack.targets);
}

#[test]
fn cr_601_2f_preview_and_payment_use_the_final_target_price() {
    use crate::support::{inspect::top_spell, play::cast};
    use managym::{
        agent::action::Action,
        state::{game_object::Target, player::ManaPayment},
    };

    let mut s = five_color_unfunded_setup(&["Luminous Rebuke", "Hill Giant", "Gray Ogre"]);
    let tapped = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[tapped]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Luminous Rebuke");
    let target = Target::Permanent(tapped);
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::ChooseTarget { target: offered, .. } if *offered == target))
        .unwrap();
    let frame = s.game().semantic_decision_frame().unwrap();
    let preview = s
        .game()
        .payment_preview(PlayerId(0), frame.revision, &frame.fingerprint, index)
        .unwrap();
    assert_eq!(preview.cost.as_deref(), Some("{1}{W}"));
    assert!(top_spell(&s).answers.chosen.is_empty());

    s.step_action(index);
    assert!(s.game().pending_choice.is_none());
    assert_eq!(top_spell(&s).answers.chosen, [target]);
    assert_eq!(top_spell(&s).spent.total(), 2);
}

/// CR 111.8: a token that has left the battlefield can't move to another
/// zone; it stays where it is until it ceases to exist.
#[test]
fn cr_111_8_token_off_the_battlefield_cannot_change_zones() {
    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let permanent = s
        .game_mut()
        .create_token("token.spirit", PlayerId(0))
        .unwrap();
    let token = s.game().state.permanents[permanent]
        .as_ref()
        .unwrap()
        .object;
    let token = s.game_mut().move_object(token, ZoneType::Graveyard);
    assert_eq!(
        s.game().state.zones.zone_of(token),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(s.game_mut().move_object(token, ZoneType::Exile), token);
    assert_eq!(
        s.game().state.zones.zone_of(token),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn cr_601_2f_recorded_tax_precedes_reductions_and_only_the_casters_tax_is_spent() {
    use crate::support::{
        inspect::top_spell,
        play::{cast_card, castable, target_opponent},
    };
    use managym::state::{
        cost_modification::{CostModification, CostSubject},
        effect::{Affected, EffectDuration, Modification, SpellCostRecord},
        player::ManaPayment,
        predicate::CardPredicate,
    };

    let mut s = five_color_unfunded_setup(&["Lightning Bolt"]);
    let caster = PlayerId(0);
    let opponent = PlayerId(1);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(1, "Mountain");
    s.allow_priority_floats();
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    let spells = CostSubject::spells(CardPredicate::noncreature());
    s.game_mut().apply_continuous(
        None,
        opponent,
        [Affected::Player(caster)],
        Modification::SpellCost(CostModification::reduce(spells.clone(), 1).into()),
        EffectDuration::EndOfTurn,
    );
    s.game_mut().apply_continuous(
        None,
        opponent,
        [Affected::Player(caster), Affected::Player(opponent)],
        Modification::NextSpellCost(CostModification::increase(spells, 2).into()),
        EffectDuration::EndOfTurn,
    );

    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, bolt));
    s.set_player_mana_pool(0, "RR");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
    let effects = &s.game().state.effects;
    assert!(!effects.has_spell_cost(caster, SpellCostRecord::Increase));
    assert!(!effects.has_spell_cost(caster, SpellCostRecord::OneShot));
    assert!(effects.has_spell_cost(caster, SpellCostRecord::GenericReduction));
    assert!(effects.has_spell_cost(opponent, SpellCostRecord::Increase));
    assert!(effects.has_spell_cost(opponent, SpellCostRecord::OneShot));
    assert!(!effects.has_spell_cost(opponent, SpellCostRecord::GenericReduction));
}

#[test]
fn cr_601_2f_recorded_spell_costs_use_their_controller_condition_and_cast_origin() {
    use crate::support::{
        inspect::{library_card, top_spell},
        play::{cast_card, castable},
    };
    use managym::{
        agent::observation::Observation,
        state::{
            ability::{
                Actor, Condition, EffectValue, ObjectSelector, PlayerQuantity, PlayerSelector,
            },
            card::{CardType, StaticAbility},
            cost_modification::{CastOrigin, CostModification, CostSubject},
            effect::{Affected, EffectDuration, Modification, SpellCostRecord},
            mana::ManaCost,
            permission::{PlayScope, PlayTerms, StaticPlay},
            player::ManaPayment,
            predicate::CardPredicate,
        },
    };

    let caster = PlayerId(0);
    let controller = PlayerId(1);
    for origin in [
        CastOrigin::Any,
        CastOrigin::OutsideHand,
        CastOrigin::Graveyard,
    ] {
        for zone in [ZoneType::Hand, ZoneType::Graveyard, ZoneType::Exile] {
            for condition_holds in [false, true] {
                let mut s = five_color_unfunded_setup(&["Hill Giant", "Sol Ring"]);
                s.allow_priority_floats();
                s.game_mut().mana_payment[0] = ManaPayment::Auto;
                s.game_mut().state.players[1].life = if condition_holds { 20 } else { 19 };
                s.force_permanent_on_battlefield(1, "Mountain");
                for _ in 0..2 {
                    s.game_mut()
                        .create_token("token.treasure", controller)
                        .unwrap();
                }
                if zone != ZoneType::Hand {
                    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
                    let source = s.game().permanent_object(ring).unwrap();
                    s.game_mut().state[source]
                        .statics
                        .push(StaticAbility::PlayPermission(
                            StaticPlay::new(
                                PlayScope::Zone {
                                    zone,
                                    owner: Actor::You,
                                },
                                PlayTerms::default(),
                            )
                            .into(),
                        ));
                    // Keep the permission source from paying for the test cast.
                    s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = true;
                }
                let giant = library_card(&s, 0, "Hill Giant");
                let giant = s.game_mut().move_object(giant, zone);
                let spells = CostSubject::Spells {
                    predicate: CardPredicate::creature(),
                    origin,
                };
                let artifacts =
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact));
                let condition = Condition::at_least(
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal),
                    20,
                );
                for modification in [
                    Modification::SpellCost(
                        CostModification::reduce(spells.clone(), artifacts.count())
                            .when(condition.clone())
                            .into(),
                    ),
                    Modification::NextSpellCost(
                        CostModification::increase(spells, ManaCost::parse("{1}"))
                            .when(condition)
                            .into(),
                    ),
                ] {
                    s.game_mut().apply_continuous(
                        None,
                        controller,
                        [Affected::Player(caster)],
                        modification,
                        EffectDuration::EndOfTurn,
                    );
                }

                if origin == CastOrigin::Graveyard {
                    let observation = Observation::for_player(s.game(), caster);
                    let effects = &observation.agent.effects;
                    assert_eq!(effects[0].description.as_deref(), Some(
                        "if your life total is at least 20, creature spells you cast from your graveyard cost {X} less, where X is the number of artifacts you control"
                    ));
                    assert_eq!(effects[1].description.as_deref(), Some(
                        "if your life total is at least 20, the next creature spell you cast from your graveyard costs {1} more"
                    ));
                    assert!(effects.iter().all(|effect| !effect.program.is_empty()));
                }
                let applies = condition_holds
                    && match origin {
                        CastOrigin::Any => true,
                        CastOrigin::OutsideHand => zone != ZoneType::Hand,
                        CastOrigin::Graveyard => zone == ZoneType::Graveyard,
                    };
                s.set_player_mana_pool(0, "2R");
                assert_eq!(
                    castable(&mut s, giant),
                    applies,
                    "{origin:?}, {zone:?}, {condition_holds}"
                );
                if !applies {
                    s.set_player_mana_pool(0, "3R");
                }
                cast_card(&mut s, giant);
                assert_eq!(top_spell(&s).spent.total(), if applies { 3 } else { 4 });
                assert_eq!(
                    s.game()
                        .state
                        .effects
                        .has_spell_cost(caster, SpellCostRecord::OneShot),
                    !applies,
                );
            }
        }
    }
}

#[test]
fn cr_601_2f_recorded_spell_cost_checks_the_graveyard_after_the_spell_moves() {
    use crate::support::{inspect::library_card, play::castable};
    use managym::state::{
        ability::{Actor, Condition, ObjectSelector},
        cost_modification::{CostModification, CostSubject},
        effect::{Affected, EffectDuration, Modification},
        predicate::CardPredicate,
    };

    let mut s = five_color_unfunded_setup(&["Think Twice", "Hill Giant"]);
    let caster = PlayerId(0);
    let spell = library_card(&s, 0, "Think Twice");
    let spell = s.game_mut().move_object(spell, ZoneType::Graveyard);
    let graveyard = ObjectSelector::graveyard(Actor::You, CardPredicate::default());
    let reduction = CostModification::reduce(CostSubject::spells(CardPredicate::noncreature()), 1)
        .when(Condition::at_least(graveyard.count(), 1));
    s.game_mut().apply_continuous(
        None,
        caster,
        [Affected::Player(caster)],
        Modification::SpellCost(reduction.into()),
        EffectDuration::EndOfTurn,
    );
    s.set_player_mana_pool(0, "1U");
    assert!(
        !castable(&mut s, spell),
        "Think Twice has already left the graveyard when priced"
    );
    let other = library_card(&s, 0, "Hill Giant");
    s.game_mut().move_object(other, ZoneType::Graveyard);
    assert!(
        castable(&mut s, spell),
        "another graveyard card satisfies the condition"
    );
}

#[test]
fn cr_601_2f_next_spell_cost_is_spent_if_it_matched_when_the_cost_was_locked() {
    use crate::support::{
        inspect::top_spell,
        play::{cast_card, pay_rest, tap_for_mana},
    };
    use managym::state::{
        ability::{Condition, ObjectSelector},
        card::CardType,
        cost_modification::{CostModification, CostSubject},
        effect::{Affected, EffectDuration, Modification},
        player::ManaPayment,
        predicate::CardPredicate,
    };

    let mut s = five_color_unfunded_setup(&["Hill Giant", "Sol Ring"]);
    let caster = PlayerId(0);
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    s.force_permanent_on_battlefield(1, "Mountain");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let giant = move_to_hand(&mut s, "Hill Giant");
    s.set_player_mana_pool(0, "R");
    let tapped_artifacts = ObjectSelector::each_you_control(CardPredicate {
        tapped: true,
        ..CardPredicate::card_type(CardType::Artifact)
    });
    let tapped_artifact = Condition::at_least(tapped_artifacts.count(), 1);
    let mut timestamps = Vec::new();
    for condition in [
        Condition::Not(Box::new(tapped_artifact.clone())),
        tapped_artifact,
    ] {
        let modifier = CostModification::reduce(CostSubject::spells(CardPredicate::creature()), 2)
            .when(condition);
        s.game_mut().apply_continuous(
            None,
            caster,
            [Affected::Player(caster)],
            Modification::NextSpellCost(modifier.into()),
            EffectDuration::EndOfTurn,
        );
        timestamps.push(s.game().player_effects(caster).last().unwrap().timestamp);
    }

    cast_card(&mut s, giant);
    tap_for_mana(&mut s, ring);
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
    let remaining: Vec<_> = s
        .game()
        .player_effects(caster)
        .map(|effect| effect.timestamp)
        .collect();
    assert_eq!(remaining, timestamps[1..]);
}

#[test]
fn cr_601_2f_thalia_increases_before_geist_reduces() {
    use crate::support::{
        inspect::top_spell,
        play::{cast_card, castable},
    };
    use managym::state::{game_object::Target, mana::Mana};

    let mut s = five_color_unfunded_setup(&[
        "Lightning Bolt",
        "Thalia, Guardian of Thraben",
        "Geist of Saint Thalia",
    ]);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, bolt));

    s.force_permanent_on_battlefield(0, "Geist of Saint Thalia");
    assert!(castable(&mut s, bolt));
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_spell(&s).spent.amounts(), Mana::parse("R").mana);
}

#[test]
fn cr_601_2f_thalia_increases_before_aangs_colored_reduction_spills() {
    use crate::support::{
        inspect::{card_of, top_spell},
        play::{activate, cast_card, castable, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&[
        "Lightning Bolt",
        "Thalia, Guardian of Thraben",
        "Avatar Aang",
        "Aang's Iceberg",
    ]);
    let aang = s.force_permanent_on_battlefield(0, "Avatar Aang");
    let iceberg = s.force_permanent_on_battlefield(0, "Aang's Iceberg");
    s.game_mut().state.turn.history[0].bent = 0b1110;
    s.set_player_mana_pool(0, "3");
    activate(&mut s, iceberg, 0);
    settle(&mut s);
    assert_eq!(
        s.game().state[card_of(&s, aang)].name,
        "Aang, Master of Elements"
    );

    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    s.set_player_mana_pool(0, "");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    assert!(castable(&mut s, bolt));
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_spell(&s).spent.total(), 0);
}

#[test]
fn cr_601_2f_noncreature_tax_applies_to_its_controllers_spell() {
    use crate::support::{
        inspect::{top_spell, zone_of},
        play::{cast_card, castable, settle, target_opponent},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_unfunded_setup(&["Thalia, Guardian of Thraben", "Lightning Bolt"]);
    s.game_mut().skip_trivial = true;
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Thalia, Guardian of Thraben");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, bolt));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));

    s.force_permanent_on_battlefield(1, "Mountain");
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "RR");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    s.assert_life(1, 17);
}

#[test]
fn cr_601_3a_even_mana_value_prohibition_checks_announced_x() {
    use crate::support::{
        inspect::{top_spell, zone_of},
        play::{cast_card, choose_mode, settle, target_opponent},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{Effect, EffectValue, ObjectSelector, TargetSpec},
            mana::ManaCost,
            player::ManaPayment,
        },
    };

    let mut s = five_color_unfunded_setup(&["Void Winnower", "Rolling Thunder"]);
    s.game_mut().skip_trivial = true;
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(1, "Void Winnower");
    s.force_permanent_on_battlefield(1, "Mountain");
    s.allow_priority_floats();
    let spell = move_to_hand(&mut s, "Rolling Thunder");
    // Use Blaze's single-target spell program and {X}{R} price.
    s.game_mut().state[spell].mana_cost = Some(ManaCost::parse("{X}{R}"));
    s.game_mut().state[spell].spell_effects = vec![Effect::deal_damage(
        EffectValue::X,
        ObjectSelector::target(TargetSpec::any_target()),
    )]
    .into();
    s.set_player_mana_pool(0, "RRRRR");
    cast_card(&mut s, spell);
    let mut values: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    values.sort_unstable();
    assert_eq!(values, [0, 2, 4]);

    choose_mode(&mut s, 4);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).x, 4);
    assert_eq!(top_spell(&s).spent.total(), 5);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    s.assert_life(1, 16);
}

#[test]
fn cr_601_3_alternative_hand_cost_does_not_reach_an_opponents_hand() {
    use crate::support::{
        inspect::{has_action, top_spell},
        play::{choose, settle, target_opponent},
    };
    use managym::{agent::action::Action, flow::cast_permission::PlayRoute};

    let mut s = response_priority_setup(&["Omniscience", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Omniscience");
    let mine = move_to_hand(&mut s, "Lightning Bolt");
    let theirs = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();

    let routes: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::CastSpell { object, route, .. } if *object == mine => *route,
            _ => None,
        })
        .collect();
    assert_eq!(routes.len(), 2);
    assert!(routes.contains(&PlayRoute::Hand));
    assert!(routes
        .iter()
        .any(|route| matches!(route, PlayRoute::Static { .. })));
    assert!(!has_action(&s, |action| matches!(
        action, Action::CastSpell { object, .. } if *object == theirs
    )));
    choose(&mut s, |action| {
        matches!(
            action, Action::CastSpell { object, route: Some(PlayRoute::Static { .. }), .. } if *object == mine
        )
    });
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 0);
    settle(&mut s);
    s.assert_life(1, 17);
}

/// A cost reduction opens no zone: neither player's graveyard nor the
/// opponent's hand is castable until an effect grants permission, and the
/// reduction then applies on top of that grant.
#[test]
fn cr_601_3_cost_reduction_alone_grants_no_permission_but_rides_on_one() {
    use crate::support::{
        inspect::top_spell,
        play::{cast_card, castable, settle},
    };
    use managym::state::{
        ability::{Actor, Effect, ObjectSelector},
        permission::{PlayDuration, PlayTerms},
        predicate::CardPredicate,
    };

    let mut s = response_priority_setup(&["Geist of Saint Thalia", "Divination", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Geist of Saint Thalia");
    let mine = plant_in_graveyard(&mut s, 0, "Divination");
    let theirs = plant_in_graveyard(&mut s, 1, "Divination");
    let their_hand = move_from_library(&mut s, 1, "Divination", ZoneType::Hand);
    let spell = move_to_hand(&mut s, "Lightning Bolt");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::exile(ObjectSelector::graveyard(
            Actor::AnyPlayer,
            CardPredicate::default(),
        )),
        Effect::GrantPlay {
            what: ObjectSelector::Moved,
            until: PlayDuration::ThisTurn,
            terms: Box::new(PlayTerms::default()),
            to_owner: false,
            keyword: None,
        },
    ]
    .into();
    s.set_player_mana_pool(0, "2U");
    for card in [mine, theirs, their_hand] {
        assert!(!castable(&mut s, card));
    }

    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, spell);
    settle(&mut s);
    assert!(!castable(&mut s, their_hand));

    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, theirs);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert_eq!(top_spell(&s).spent.total(), 2);
    settle(&mut s);
    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, mine);
    assert_eq!(top_spell(&s).spent.total(), 2);
    settle(&mut s);
}

#[test]
fn cr_601_3_permission_opens_an_opponents_exiled_graveyard_card() {
    use crate::support::{
        inspect::{now, top_spell, zone_of},
        play::{cast_card, castable, settle, target_opponent},
    };
    use managym::state::{
        ability::{Actor, Effect, ObjectSelector},
        permission::{PlayDuration, PlayTerms},
        predicate::CardPredicate,
    };

    let mut s = response_priority_setup(&["Divination", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
    let spell = move_to_hand(&mut s, "Divination");
    // Exile graveyard cards and let the resolving player cast them this turn.
    s.game_mut().state[spell].spell_effects = vec![
        Effect::exile(ObjectSelector::graveyard(
            Actor::AnyPlayer,
            CardPredicate::default(),
        )),
        Effect::GrantPlay {
            what: ObjectSelector::Moved,
            until: PlayDuration::ThisTurn,
            terms: Box::new(PlayTerms::default()),
            to_owner: false,
            keyword: None,
        },
    ]
    .into();
    s.set_player_mana_pool(0, "2UR");
    assert!(!castable(&mut s, bolt));
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));

    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert_eq!(top_spell(&s).controller, PlayerId(0));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state[now(&s, bolt)].owner, PlayerId(1));
    s.assert_life(1, 17);
}

fn creature_chosen_by_an_opponent() -> managym::state::ability::Effect {
    use managym::state::ability::{Effect, TargetRequirement, TargetSpec};
    Effect::TargetClause {
        requirement: Box::new(TargetRequirement {
            opponent_chooses: true,
            ..TargetRequirement::one(TargetSpec::creature())
        }),
        effects: vec![Effect::gain_life(1)],
    }
}

/// CR 601.2c — a spell that says an opponent chooses a target offers that
/// choice to the opponent.
#[test]
fn cr_601_2c_an_opponent_chooses_a_spell_target() {
    use crate::support::play::{cast_card, resolve_top};
    use managym::{agent::action::ActionSpaceKind, state::game_object::PlayerId};

    let mut s = five_color_setup(&["Lightning Bolt", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_card_in_hand(0, "Lightning Bolt");
    let spell = crate::support::inspect::owned_card(&s, 0, "Lightning Bolt");
    s.game_mut().state[spell].spell_effects = vec![creature_chosen_by_an_opponent()].into();
    // `cast` by name could pick an unmodified copy.
    cast_card(&mut s, spell);

    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));

    // The opponent's choice completes the announcement, and "you" is still
    // the controller as it resolves.
    s.choose_target_named("Hill Giant");
    resolve_top(&mut s);
    s.assert_life(0, 21);
    s.assert_life(1, 20);
}

/// CR 603.3d — the same instruction on a triggered ability.
#[test]
fn cr_603_3d_an_opponent_chooses_a_trigger_target() {
    use crate::support::{inspect::card_of, play::resolve_top};
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::{Ability, Actor, TriggerCondition, TurnStep},
            game_object::PlayerId,
        },
    };

    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let object = card_of(&s, source);
    inject_ability(
        &mut s,
        object,
        Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: None,
            program: vec![creature_chosen_by_an_opponent()].into(),
        },
    );
    s.advance_to_active_step(0, StepKind::End);

    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));

    // The opponent's choice completes the announcement, and "you" is still
    // the controller as it resolves.
    s.choose_target_named("Hill Giant");
    resolve_top(&mut s);
    s.assert_life(0, 21);
    s.assert_life(1, 20);
}
