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
        requirement: TargetRequirement {
            min: 2,
            max: 2,
            ..TargetRequirement::one(TargetSpec::Creature)
        },
        effects: vec![Effect::tap(ObjectSelector::ClauseTarget(0))],
    }];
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
            requirement: TargetRequirement::one(TargetSpec::Permanent {
                predicate: CardPredicate {
                    card_type: Some(card_type),
                    ..Default::default()
                },
            }),
            effects: vec![Effect::destroy(ObjectSelector::ClauseTarget(index))],
        })
        .collect();
    cast_card(&mut s, spell);
    for _ in 0..2 {
        assert!(s.choose_target(Target::Permanent(land)));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).targets, [Target::Permanent(land); 2]);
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

/// CR 601.2a — the card becomes the spell on the stack as casting begins, so
/// it is already there while its targets are chosen. A fork taken there
/// finishes independently, and a Command bound to the earlier priority
/// decision is rejected without touching the game.
#[test]
fn cr_601_2a_a_hand_spell_is_on_the_stack_while_it_is_announced() {
    use crate::support::{
        inspect::zone_of,
        play::{cast_card, choose, settle},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            decision_surface::{
                CandidateValue, ChoiceAnswer, ChoiceStep, DecisionSubmission, DecisionSurfaceError,
                DecisionVerb, SubjectRef,
            },
        },
        state::{game_object::Target, stack_object::StackObject},
    };

    let mut s = five_color_setup(&["Lightning Bolt", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    let priority = s.game().structured_priority_offers().unwrap();
    let offer = priority
        .projection()
        .offers
        .iter()
        .find(|offer| offer.verb == DecisionVerb::Cast)
        .expect("Bolt cast offer");
    let [ChoiceStep::Select {
        role, candidates, ..
    }] = offer.choices.as_slice()
    else {
        panic!("expected one target step")
    };
    let opponent = candidates
        .initial
        .as_deref()
        .unwrap()
        .iter()
        .find(|candidate| {
            matches!(
                candidate.value,
                CandidateValue::Subject {
                    subject: SubjectRef::Player { id: 1 }
                }
            )
        })
        .unwrap()
        .id;
    let submission = DecisionSubmission {
        offer_id: offer.id,
        answers: vec![ChoiceAnswer::Candidates {
            role: *role,
            candidates: vec![opponent],
        }],
    };

    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, bolt);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Stack));
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand - 1);
    let [StackObject::Spell(spell)] = s.game().state.stack_objects.as_slice() else {
        panic!("the announced spell is the only stack object")
    };
    assert_eq!(spell.cast_from, ZoneType::Hand);
    assert!(spell.targets.is_empty());

    let before = format!("{:?}", s.game());
    assert!(matches!(
        s.game_mut().apply_offer_submission(&priority, &submission),
        Err(DecisionSurfaceError::StaleOrIllegal(_))
    ));
    assert_eq!(format!("{:?}", s.game()), before);

    let mut fork = s.clone();
    let at_player = |action: &Action| matches!(action, Action::ChooseTarget { target: Target::Player(p), .. } if p.0 == 1);
    choose(&mut fork, at_player);
    settle(&mut fork);
    assert_eq!(fork.life(1), 17);
    assert_eq!(zone_of(&fork, bolt), Some(ZoneType::Graveyard));

    // The root is untouched by its fork and finishes the same way.
    assert_eq!(format!("{:?}", s.game()), before);
    choose(&mut s, at_player);
    settle(&mut s);
    assert_eq!(s.life(1), 17);
}
