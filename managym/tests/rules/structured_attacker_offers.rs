use std::collections::{BTreeMap, BTreeSet};

use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        decision_surface::{
            Candidate, CandidateId, CandidateSource, CandidateSourceId, CandidateValue,
            ChoiceAnswer, ChoiceStep, DecisionOption, DecisionOptionId, DecisionProjection,
            DecisionSubmission, DecisionSurfaceError, DecisionVerb, ObjectRenderId, PromptKind,
            RoleId, SubjectRef,
        },
        observation::Observation,
    },
    flow::turn::StepKind,
    state::game_object::PermanentId,
    Game,
};

use crate::support::game::Scenario;

fn ur_lessons_deck() -> BTreeMap<String, usize> {
    BTreeMap::from([
        ("Island".to_string(), 9),
        ("Mountain".to_string(), 8),
        ("Tiger-Seal".to_string(), 2),
        ("Otter-Penguin".to_string(), 2),
        ("Fire Nation Cadets".to_string(), 2),
        ("First-Time Flyer".to_string(), 2),
        ("Forecasting Fortune Teller".to_string(), 1),
        ("Dragonfly Swarm".to_string(), 1),
        ("Firebending Lesson".to_string(), 4),
        ("Igneous Inspiration".to_string(), 2),
        ("Pop Quiz".to_string(), 2),
        ("Divide by Zero".to_string(), 2),
        ("It'll Quench Ya!".to_string(), 2),
        ("Accumulate Wisdom".to_string(), 2),
    ])
}

fn gw_allies_deck() -> BTreeMap<String, usize> {
    BTreeMap::from([
        ("Plains".to_string(), 9),
        ("Forest".to_string(), 8),
        ("Water Tribe Rallier".to_string(), 2),
        ("Invasion Reinforcements".to_string(), 2),
        ("Compassionate Healer".to_string(), 2),
        ("Earth Kingdom Jailer".to_string(), 2),
        ("White Lotus Reinforcements".to_string(), 2),
        ("Earth King's Lieutenant".to_string(), 2),
        ("Kyoshi Warriors".to_string(), 2),
        ("Badgermole Cub".to_string(), 2),
        ("Suki, Kyoshi Warrior".to_string(), 1),
        ("South Pole Voyager".to_string(), 1),
        ("Allies at Last".to_string(), 2),
        ("Yip Yip!".to_string(), 1),
        ("Fancy Footwork".to_string(), 2),
    ])
}

fn arranged_attack_scenario(
    active_deck: BTreeMap<String, usize>,
    defending_deck: BTreeMap<String, usize>,
    attacker_names: &[&str],
    seed: u64,
) -> Scenario {
    let mut scenario = Scenario::new(active_deck, defending_deck, seed);
    scenario.advance_to_active_step(0, StepKind::Main);
    let attackers: Vec<PermanentId> = attacker_names
        .iter()
        .map(|name| scenario.force_permanent_on_battlefield(0, name))
        .collect();
    for attacker in attackers {
        let permanent = scenario.game_mut().state.permanents[attacker]
            .as_mut()
            .expect("arranged attacker should exist");
        permanent.summoning_sick = false;
        permanent.tapped = false;
    }
    scenario.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(
        scenario.action_space().kind,
        ActionSpaceKind::DeclareAttacker
    );
    scenario
}

fn attacker_offer(set: &managym::agent::decision_surface::DecisionSurface) -> &DecisionOption {
    let projection = set.projection();
    assert_eq!(projection.kind, PromptKind::DeclareAttackers);
    assert_eq!(projection.offers.len(), 1);
    let offer = &projection.offers[0];
    assert_eq!(offer.actor, projection.actor);
    assert_eq!(offer.verb, DecisionVerb::DeclareAttackers);
    offer
}

fn attacker_candidates(offer: &DecisionOption) -> (RoleId, &[Candidate]) {
    let [ChoiceStep::Select {
        role,
        candidates,
        min,
        max,
        ordered,
        distinct,
        ..
    }] = offer.choices.as_slice()
    else {
        panic!("attacker offer should contain one select step")
    };
    let candidates = candidates.initial.as_deref().expect("initial candidates");
    assert_eq!(*min, 0);
    assert_eq!(usize::from(*max), candidates.len());
    assert!(!ordered);
    assert!(distinct);
    (*role, candidates)
}

fn subject_entity(candidate: &Candidate) -> u32 {
    let CandidateValue::Subject {
        subject: SubjectRef::Object { id },
    } = candidate.value
    else {
        panic!("attacker candidate should name a permanent")
    };
    id.entity
}

fn submission_for_mask(
    offer: &DecisionOption,
    role: RoleId,
    candidates: &[Candidate],
    mask: usize,
) -> (DecisionSubmission, BTreeSet<u32>) {
    let mut selected_candidates = Vec::new();
    let mut selected_entities = BTreeSet::new();
    for (index, candidate) in candidates.iter().enumerate() {
        if mask & (1 << index) != 0 {
            selected_candidates.push(candidate.id);
            selected_entities.insert(subject_entity(candidate));
        }
    }
    (
        DecisionSubmission {
            offer_id: offer.id,
            answers: vec![ChoiceAnswer::Candidates {
                role,
                candidates: selected_candidates,
            }],
        },
        selected_entities,
    )
}

/// Translate one complete structured declaration back through the preserved
/// fixed-action ABI. This deliberately uses only the public legacy prompts;
/// it is the independent oracle for the new atomic command path.
fn apply_legacy_attacker_adapter(game: &mut Game, selected_entities: &BTreeSet<u32>) {
    let mut remaining_selected = selected_entities.clone();
    while game
        .action_space()
        .is_some_and(|space| space.kind == ActionSpaceKind::DeclareAttacker)
    {
        let space = game.action_space().expect("legacy attacker prompt");
        let permanent_id = space
            .actions
            .iter()
            .find_map(|action| match action {
                Action::DeclareAttacker { permanent, .. } => Some(*permanent),
                _ => None,
            })
            .expect("legacy attacker prompt should name a permanent");
        let entity = game.state.permanents[permanent_id]
            .as_ref()
            .expect("legacy attacker should exist")
            .id
            .0;
        let mut attack = remaining_selected.remove(&entity);
        if !attack {
            let asked_obj = game
                .permanent_object(permanent_id)
                .expect("asked attacker object");
            let donor_entity = game
                .state
                .combat
                .as_ref()
                .into_iter()
                .flat_map(|combat| combat.attackers_to_declare.iter().rev().copied())
                .find_map(|other| {
                    let other_entity = game.state.permanents[other].as_ref()?.id.0;
                    if !remaining_selected.contains(&other_entity) {
                        return None;
                    }
                    let other_obj = game.permanent_object(other)?;
                    game.interchangeable(asked_obj, other_obj)
                        .then_some(other_entity)
                });
            if let Some(donor) = donor_entity {
                remaining_selected.remove(&donor);
                attack = true;
            }
        }
        let action_index = space
            .actions
            .iter()
            .position(|action| {
                matches!(
                    action,
                    Action::DeclareAttacker {
                        permanent,
                        attack: offered,
                        ..
                    } if *permanent == permanent_id && offered.is_some() == attack
                )
            })
            .expect("legacy ABI should represent attack and decline");
        game.step(action_index)
            .expect("legacy attacker action should apply");
    }
    assert!(
        remaining_selected.is_empty(),
        "structured selection must be representable by legacy prompts"
    );
}

fn assert_equivalent_surface(structured: &Game, legacy: &Game) {
    // The atomic command is one external decision while the compatibility
    // adapter walks every legacy binary prompt. Their decision epochs must
    // therefore differ even though the resulting rules and viewer surfaces
    // are equivalent. Search-state snapshots intentionally include that
    // authority epoch, so compare the semantic surface explicitly here.
    assert_eq!(
        structured.state.deterministic_hash(),
        legacy.state.deterministic_hash()
    );
    assert_eq!(structured.action_space(), legacy.action_space());
    assert_eq!(
        serde_json::to_value(&structured.pending_choice).expect("pending choice serializes"),
        serde_json::to_value(&legacy.pending_choice).expect("pending choice serializes")
    );
    assert_eq!(structured.skip_trivial, legacy.skip_trivial);
    assert_eq!(structured.skip_trivial_count, legacy.skip_trivial_count);
    for viewer in [
        managym::state::game_object::PlayerId(0),
        managym::state::game_object::PlayerId(1),
    ] {
        assert_eq!(
            Observation::for_player(structured, viewer),
            Observation::for_player(legacy, viewer)
        );
    }
}

#[test]
fn structured_attacker_offer_exhausts_two_deck_declarations_past_32() {
    let fixtures = [
        (
            gw_allies_deck(),
            ur_lessons_deck(),
            vec![
                "Water Tribe Rallier",
                "Invasion Reinforcements",
                "Compassionate Healer",
                "Earth Kingdom Jailer",
                "White Lotus Reinforcements",
                "Kyoshi Warriors",
            ],
        ),
        (
            ur_lessons_deck(),
            gw_allies_deck(),
            vec![
                "Tiger-Seal",
                "Otter-Penguin",
                "Fire Nation Cadets",
                "First-Time Flyer",
                "Forecasting Fortune Teller",
                "Dragonfly Swarm",
            ],
        ),
    ];

    for (fixture_index, (active, defending, attacker_names)) in fixtures.into_iter().enumerate() {
        let root = arranged_attack_scenario(
            active,
            defending,
            &attacker_names,
            188 + fixture_index as u64,
        )
        .game()
        .clone();
        let set = root
            .decision_candidate_surface()
            .expect("structured attacker offer");
        let offer = attacker_offer(&set);
        let (role, candidates) = attacker_candidates(offer);
        assert_eq!(candidates.len(), 6);
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.id)
                .collect::<BTreeSet<_>>()
                .len(),
            candidates.len()
        );

        let declaration_count = 1_usize << candidates.len();
        assert_eq!(declaration_count, 64);
        assert!(
            declaration_count > 32,
            "fixture must exceed the legacy tensor width"
        );
        assert_eq!(
            root.action_space().expect("legacy prompt").actions.len(),
            2,
            "the preserved ABI remains sequential instead of enumerating subsets"
        );

        // Six candidates encode all 64 subsets. Execute every one through the
        // atomic path and independently through the old binary prompt chain.
        for mask in 0..declaration_count {
            let (submission, selected_entities) =
                submission_for_mask(offer, role, candidates, mask);
            let mut structured = root.clone();
            let mut legacy = root.clone();
            structured
                .apply_offer_submission(&set, &submission)
                .expect("every projected declaration should be legal");
            apply_legacy_attacker_adapter(&mut legacy, &selected_entities);
            assert_equivalent_surface(&structured, &legacy);
        }
    }
}

#[test]
fn structured_attacker_offer_is_prompt_bound_and_rejects_bad_selections() {
    let mut root = arranged_attack_scenario(
        gw_allies_deck(),
        ur_lessons_deck(),
        &[
            "Water Tribe Rallier",
            "Invasion Reinforcements",
            "Compassionate Healer",
        ],
        190,
    )
    .game()
    .clone();
    let set = root.structured_attacker_offers().expect("attacker offer");
    let offer = attacker_offer(&set);
    let (role, candidates) = attacker_candidates(offer);

    assert_eq!(
        set.decode(&DecisionSubmission {
            offer_id: offer.id,
            answers: Vec::new(),
        }),
        Err(DecisionSurfaceError::MissingAnswer(role))
    );
    assert_eq!(
        set.decode(&DecisionSubmission {
            offer_id: offer.id,
            answers: vec![ChoiceAnswer::Candidates {
                role,
                candidates: vec![CandidateId(999)],
            }],
        }),
        Err(DecisionSurfaceError::UnknownCandidate(CandidateId(999)))
    );
    assert_eq!(
        set.decode(&DecisionSubmission {
            offer_id: offer.id,
            answers: vec![ChoiceAnswer::Candidates {
                role,
                candidates: vec![candidates[0].id, candidates[0].id],
            }],
        }),
        Err(DecisionSurfaceError::DuplicateCandidate(candidates[0].id))
    );

    let (empty_submission, _) = submission_for_mask(offer, role, candidates, 0);
    let legacy_decline = root
        .action_space()
        .expect("legacy prompt")
        .actions
        .iter()
        .position(|action| matches!(action, Action::DeclareAttacker { attack: None, .. }))
        .expect("legacy decline");
    root.step(legacy_decline)
        .expect("advance to a later attacker prompt");
    let before = format!("{root:?}");
    assert!(matches!(
        root.apply_offer_submission(&set, &empty_submission),
        Err(DecisionSurfaceError::StaleOrIllegal(_))
    ));
    assert_eq!(
        format!("{root:?}"),
        before,
        "rejection must not mutate state"
    );
}

#[test]
fn structured_attacker_adapter_matches_seeded_two_deck_traces() {
    for (case, (active, defending)) in [
        (gw_allies_deck(), ur_lessons_deck()),
        (ur_lessons_deck(), gw_allies_deck()),
    ]
    .into_iter()
    .enumerate()
    {
        for seed_offset in 0..2_u64 {
            let seed = 0x1880 + case as u64 * 16 + seed_offset;
            let mut structured = Game::new(
                vec![
                    managym::PlayerConfig::new("active", active.clone()),
                    managym::PlayerConfig::new("defending", defending.clone()),
                ],
                seed,
                false,
            );
            let mut legacy = structured.clone();
            let mut structured_trace = Vec::new();
            let mut legacy_trace = Vec::new();
            let mut checkpoints = 0_usize;

            while !structured.is_game_over() {
                assert_eq!(structured.is_game_over(), legacy.is_game_over());
                assert_eq!(structured.action_space(), legacy.action_space());
                let space = structured.action_space().expect("live action space");

                if space.kind == ActionSpaceKind::DeclareAttacker {
                    let set = structured
                        .decision_candidate_surface()
                        .expect("structured attacker offer in acceptance game");
                    let offer = attacker_offer(&set);
                    let mut answers = Vec::new();
                    let mut selected_entities = BTreeSet::new();
                    for ChoiceStep::Select {
                        role,
                        candidates,
                        max,
                        ..
                    } in &offer.choices
                    {
                        let list = candidates.initial.as_deref().expect("initial candidates");
                        if *max == 1 && list.len() > 1 {
                            // Count-based equivalence-class role: pick 0..=list.len().
                            let count = (seed
                                .wrapping_add(checkpoints as u64 * 0x9e37)
                                .wrapping_add(u64::from(role.0) * 0x85eb)
                                as usize)
                                % (list.len() + 1);
                            if count == 0 {
                                answers.push(ChoiceAnswer::Candidates {
                                    role: *role,
                                    candidates: Vec::new(),
                                });
                            } else {
                                answers.push(ChoiceAnswer::Candidates {
                                    role: *role,
                                    candidates: vec![list[count - 1].id],
                                });
                                for candidate in &list[..count] {
                                    selected_entities.insert(subject_entity(candidate));
                                }
                            }
                        } else {
                            let mut chosen = Vec::new();
                            for candidate in list {
                                let bit = seed
                                    .wrapping_add(checkpoints as u64 * 0x9e37)
                                    .wrapping_add(u64::from(candidate.id.0) * 0x85eb)
                                    .count_ones()
                                    & 1;
                                if bit == 1 {
                                    chosen.push(candidate.id);
                                    selected_entities.insert(subject_entity(candidate));
                                }
                            }
                            answers.push(ChoiceAnswer::Candidates {
                                role: *role,
                                candidates: chosen,
                            });
                        }
                    }
                    let submission = DecisionSubmission {
                        offer_id: offer.id,
                        answers,
                    };
                    structured
                        .apply_offer_submission(&set, &submission)
                        .expect("seeded structured declaration");
                    apply_legacy_attacker_adapter(&mut legacy, &selected_entities);
                    // The two engines took different ABI paths at this
                    // boundary, so compare the complete semantic surface.
                    assert_equivalent_surface(&structured, &legacy);
                } else {
                    let action_count = space.actions.len();
                    assert!(action_count > 0);
                    let action =
                        seed.wrapping_add(checkpoints as u64 * 0x9e37_79b9)
                            .wrapping_mul(0xbf58_476d_1ce4_e5b9) as usize
                            % action_count;
                    structured
                        .step(action)
                        .expect("structured-side legacy step");
                    legacy.step(action).expect("legacy-side step");
                }

                structured_trace.push(
                    Observation::new(&structured, &structured.state.observation_events).to_json(),
                );
                legacy_trace
                    .push(Observation::new(&legacy, &legacy.state.observation_events).to_json());
                assert_eq!(structured_trace.last(), legacy_trace.last());
                assert_eq!(structured.action_space(), legacy.action_space());
                assert_eq!(structured.state.events, legacy.state.events);
                assert_eq!(structured.state.pending_events, legacy.state.pending_events);
                assert_eq!(
                    structured.state.observation_events,
                    legacy.state.observation_events
                );
                checkpoints += 1;
                assert!(
                    checkpoints < 50_000,
                    "seed {seed}: acceptance game appears stuck"
                );
            }

            assert!(legacy.is_game_over());
            assert_eq!(structured.winner_index(), legacy.winner_index());
            assert_eq!(structured_trace, legacy_trace);
            assert_equivalent_surface(&structured, &legacy);
        }
    }
}

#[test]
fn structured_attacker_offer_fixture_matches_typed_wire_shape() {
    let labels = [
        "Water Tribe Rallier",
        "Water Tribe Rallier",
        "Invasion Reinforcements",
        "Invasion Reinforcements",
        "Compassionate Healer",
        "Compassionate Healer",
    ];
    let candidates = labels
        .iter()
        .enumerate()
        .map(|(index, label)| Candidate {
            id: CandidateId(index as u32),
            value: CandidateValue::Subject {
                subject: SubjectRef::Object {
                    id: ObjectRenderId {
                        entity: 201 + index as u32,
                        incarnation: 0,
                    },
                },
            },
            label: (*label).to_string(),
            help: None,
            preview: None,
        })
        .collect();
    let projection = DecisionProjection {
        actor: 0,
        kind: PromptKind::DeclareAttackers,
        offers: vec![DecisionOption {
            id: DecisionOptionId(0),
            actor: 0,
            verb: DecisionVerb::DeclareAttackers,
            public_commitment: None,
            source: None,
            label: "Declare attackers".to_string(),
            help: None,
            choices: vec![ChoiceStep::Select {
                role: RoleId(1),
                label: "Attackers".to_string(),
                candidates: CandidateSource {
                    id: CandidateSourceId(0),
                    depends_on: Vec::new(),
                    initial: Some(candidates),
                },
                min: 0,
                max: 6,
                ordered: false,
                distinct: true,
            }],
            confirm_label: "Declare attackers".to_string(),
        }],
    };

    let fixture = include_str!("../fixtures/structured_declare_attackers_offer.json");
    let fixture_value: serde_json::Value =
        serde_json::from_str(fixture).expect("fixture JSON should parse");
    assert_eq!(
        serde_json::to_value(&projection).expect("projection should serialize"),
        fixture_value
    );
    assert_eq!(
        serde_json::from_str::<DecisionProjection>(fixture).expect("fixture should deserialize"),
        projection
    );
}

#[test]
fn compound_lowering_preserves_root_and_all_attacker_subsets() {
    let deck = BTreeMap::from([("Gray Ogre".to_string(), 20), ("Mountain".to_string(), 20)]);
    let scenario = arranged_attack_scenario(deck.clone(), deck, &["Gray Ogre"; 6], 814);
    let game = scenario.game();
    let root = game
        .semantic_observation(managym::state::game_object::PlayerId(0))
        .unwrap();
    let offers = game.compound_offers().unwrap();
    let offer = attacker_offer(&offers);
    // 6 identical Gray Ogres fold into 1 count-based role (counts 0..=6 -> 7 declarations).
    let [ChoiceStep::Select {
        role,
        candidates,
        min,
        max,
        ordered,
        distinct,
        ..
    }] = offer.choices.as_slice()
    else {
        panic!("expected one count-based attacker role");
    };
    let list = candidates.initial.as_deref().expect("initial candidates");
    assert_eq!((*min, *max), (0, 1));
    assert!(!ordered && *distinct);
    assert_eq!(list.len(), 6);
    assert_eq!(list[0].label, "Gray Ogre");
    assert_eq!(list[5].label, "6 × Gray Ogre");
    for count in 0..=6 {
        let submission = DecisionSubmission {
            offer_id: offer.id,
            answers: vec![ChoiceAnswer::Candidates {
                role: *role,
                candidates: if count == 0 {
                    Vec::new()
                } else {
                    vec![list[count - 1].id]
                },
            }],
        };
        let commands = game.compound_commands(&offers, &submission).unwrap();
        assert_eq!(commands.len(), 6);
        let mut sequential = game.clone();
        let mut atomic = game.clone();
        atomic.apply_offer_submission(&offers, &submission).unwrap();
        for command in commands {
            sequential.execute_semantic_command(&command).unwrap();
        }
        // Canonical execution consumes the observation-event queue on every step.
        atomic.take_observation_events();
        assert_equivalent_surface(&atomic, &sequential);
    }
    assert_eq!(
        serde_json::to_value(root).unwrap(),
        serde_json::to_value(
            game.semantic_observation(managym::state::game_object::PlayerId(0))
                .unwrap()
        )
        .unwrap()
    );
}

#[test]
fn compound_decline_stops_before_a_later_attacker_declaration() {
    use managym::state::game_object::PlayerId;

    for opponent_has_attacker in [true, false] {
        let deck = BTreeMap::from([("Gray Ogre".to_string(), 40)]);
        let mut scenario = Scenario::new(deck.clone(), deck, 815);
        scenario.advance_to_active_step(0, StepKind::Main);
        scenario.game_mut().scenario_clear_hand(PlayerId(0));
        scenario.game_mut().scenario_clear_hand(PlayerId(1));
        let attacker = scenario.force_permanent_on_battlefield(0, "Gray Ogre");
        scenario.game_mut().state.permanents[attacker]
            .as_mut()
            .unwrap()
            .summoning_sick = false;
        if opponent_has_attacker {
            scenario.force_permanent_on_battlefield(1, "Gray Ogre");
        }
        scenario.advance_to_active_step(0, StepKind::DeclareAttackers);
        scenario.game_mut().skip_trivial = true;
        let game = scenario.game();
        let root = game.state.deterministic_hash();
        let turn = game.state.turn.turn_number;
        let offers = game.compound_offers().unwrap();
        let offer = attacker_offer(&offers);
        let (role, candidates) = attacker_candidates(offer);
        assert_eq!(candidates.len(), 1);
        let (submission, _) = submission_for_mask(offer, role, candidates, 0);

        // One native decline is the independent oracle. With no castable cards,
        // tick skips directly to another declaration, sometimes by the same actor.
        let mut expected = game.clone();
        let decline = expected
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::DeclareAttacker { attack: None, .. }))
            .unwrap();
        expected.step(decline).unwrap();
        let expected_actor = PlayerId(usize::from(opponent_has_attacker));
        assert_eq!(
            expected.action_space().unwrap().kind,
            ActionSpaceKind::DeclareAttacker
        );
        assert_eq!(
            expected.action_space().unwrap().player,
            Some(expected_actor)
        );
        assert_eq!(
            expected.state.turn.turn_number,
            turn + if opponent_has_attacker { 1 } else { 2 }
        );

        let commands = game.compound_commands(&offers, &submission).unwrap();
        assert_eq!(commands.len(), 1);
        assert_eq!(game.state.deterministic_hash(), root);
        let mut replay = game.clone();
        replay.execute_semantic_command(&commands[0]).unwrap();
        expected.take_observation_events();
        assert_equivalent_surface(&replay, &expected);
    }
}

/// Every declaration reachable through `compound_offers`, recorded as the
/// attacking (tapped) subset of `tracked`; the defender's land drop stops
/// trivial skipping before the attacker's next untap step. Each offer and attacker mask must
/// apply; none may fail as stale, invariant or wrong-decision.
fn reachable_declarations(
    game: &Game,
    tracked: &[(PermanentId, &'static str)],
) -> BTreeSet<BTreeSet<&'static str>> {
    if !game
        .action_space()
        .is_some_and(|space| space.kind == ActionSpaceKind::DeclareAttacker)
    {
        return BTreeSet::from([tracked
            .iter()
            .filter(|(id, _)| game.state.permanents[*id].as_ref().unwrap().tapped)
            .map(|(_, name)| *name)
            .collect()]);
    }
    let offers = game.compound_offers().expect("attacker declaration offers");
    let mut submissions = Vec::new();
    if offers.projection().offers[0].verb == DecisionVerb::DeclareAttackers {
        let offer = attacker_offer(&offers);
        let (role, candidates) = attacker_candidates(offer);
        assert!(
            candidates
                .iter()
                .all(|candidate| candidate.label != "Juggernaut"),
            "a must-attack creature is never an optional candidate"
        );
        for mask in 0..1 << candidates.len() {
            submissions.push(submission_for_mask(offer, role, candidates, mask).0);
        }
    } else {
        for offer in &offers.projection().offers {
            submissions.push(DecisionSubmission {
                offer_id: offer.id,
                answers: Vec::new(),
            });
        }
    }
    let mut reached = BTreeSet::new();
    for submission in submissions {
        let mut next = game.clone();
        next.apply_offer_submission(&offers, &submission)
            .expect("every offered declaration applies");
        reached.extend(reachable_declarations(&next, tracked));
    }
    reached
}

#[test]
fn compound_offers_require_a_creature_that_attacks_each_combat() {
    use managym::state::game_object::PlayerId;

    let deck = BTreeMap::from([
        ("Gray Ogre".to_string(), 10),
        ("Juggernaut".to_string(), 10),
        ("Mountain".to_string(), 20),
    ]);
    for skip_trivial in [false, true] {
        for order in [["Gray Ogre", "Juggernaut"], ["Juggernaut", "Gray Ogre"]] {
            let mut scenario = Scenario::new(deck.clone(), deck.clone(), 816);
            scenario.advance_to_active_step(0, StepKind::Main);
            scenario.game_mut().scenario_clear_hand(PlayerId(0));
            let tracked: Vec<_> = order
                .iter()
                .map(|name| {
                    let id = scenario.force_permanent_on_battlefield(0, name);
                    scenario.game_mut().state.permanents[id]
                        .as_mut()
                        .unwrap()
                        .summoning_sick = false;
                    (id, *name)
                })
                .collect();
            scenario.game_mut().skip_trivial = skip_trivial;
            scenario.advance_to_active_step(0, StepKind::DeclareAttackers);
            let game = scenario.game();
            assert_eq!(
                game.action_space().unwrap().kind,
                ActionSpaceKind::DeclareAttacker
            );
            let juggernaut = tracked[order.iter().position(|n| *n == "Juggernaut").unwrap()].0;
            let juggernaut_pending = game.action_space().unwrap().actions.iter().any(
                |action| matches!(action, Action::DeclareAttacker { permanent, .. } if *permanent == juggernaut),
            ) || game
                .state
                .combat
                .as_ref()
                .is_some_and(|combat| combat.attackers_to_declare.contains(&juggernaut));
            if juggernaut_pending {
                assert!(matches!(
                    game.structured_attacker_offers(),
                    Err(DecisionSurfaceError::WrongDecision)
                ));
            }
            assert_eq!(
                reachable_declarations(game, &tracked),
                BTreeSet::from([
                    BTreeSet::from(["Juggernaut"]),
                    BTreeSet::from(["Gray Ogre", "Juggernaut"]),
                ]),
                "skip_trivial {skip_trivial}, order {order:?}"
            );
        }
    }
}
