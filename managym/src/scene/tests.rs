//! Read directed engine positions through the same Scene used by Env.
use super::*;
use crate::{
    agent::action::Action,
    flow::{event::GameEvent, proposed_event::EventCause},
    state::{
        ability::{EffectValue, ObjectSelector, TargetSpec},
        game_object::PermanentId,
        mana::Mana,
        permanent::CounterKind,
    },
};

pub(crate) fn check_trigger_causes(scene: &Scene, event_depths: &[i32]) {
    let ordering = scene.prompt_kind == PromptKind::OrderTriggers.word();
    let occurrences: Vec<_> = if ordering {
        scene.offers.iter().map(|offer| offer.focus[0]).collect()
    } else {
        assert_eq!(scene.prompt_kind, PromptKind::Priority.word());
        scene
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(node, row)| {
                matches!(&row.data, NodeData::Ability(a) if a.stack_depth > 0).then_some(node)
            })
            .collect()
    };
    assert_eq!(occurrences.len(), event_depths.len());
    let spell = |depth| {
        scene
            .nodes
            .iter()
            .position(|row| matches!(&row.data, NodeData::Spell(s) if s.stack_depth == depth))
            .unwrap()
    };
    let source = spell(if ordering { 2 } else { 5 });
    let expected: Vec<_> = occurrences
        .iter()
        .copied()
        .zip(event_depths.iter().map(|&depth| spell(depth)))
        .collect();
    assert_eq!(links(scene, EdgeRole::TriggeredBy), expected);
    assert_eq!(
        links(scene, EdgeRole::Source),
        occurrences
            .iter()
            .map(|&node| (node, source))
            .collect::<Vec<_>>()
    );
    assert!(occurrences
        .windows(2)
        .all(|pair| scene.nodes[pair[0]].programs == scene.nodes[pair[1]].programs));
}

fn links(scene: &Scene, role: EdgeRole) -> Vec<(usize, usize)> {
    let mut pairs: Vec<_> = scene
        .edges
        .iter()
        .filter(|edge| edge.role == role.word())
        .map(|edge| (edge.source, edge.target))
        .collect();
    pairs.sort_unstable();
    pairs
}

pub(crate) fn check_bonus_mana_choice(
    game: &Game,
    source: ObjectId,
    tapped: ObjectId,
    subject: CardDefId,
) {
    let scene = project(game).unwrap();
    let prompt = scene.nodes.len() - 1;
    assert_eq!(scene.prompt_kind, PromptKind::AddMana.word());
    assert_eq!(
        scene.nodes[prompt].programs,
        [program(&Mana::parse("UR")).unwrap()]
    );
    let join = |role| {
        let [(_, to)] = links(&scene, role)
            .into_iter()
            .filter(|(from, _)| *from == prompt)
            .collect::<Vec<_>>()[..]
        else {
            panic!("one prompt join for the requested role");
        };
        to
    };
    let source_node = join(EdgeRole::Source);
    let tapped_node = join(EdgeRole::TriggeredBy);
    assert_eq!(
        scene.nodes[source_node].definition,
        Some(game.state[source].definition_id.0)
    );
    assert_eq!(
        scene.nodes[tapped_node].definition,
        Some(game.state[tapped].definition_id.0)
    );
    let payment = &scene.nodes[join(EdgeRole::About)];
    assert_eq!(payment.definition, Some(subject.0));
    assert_eq!(
        payment.programs.last(),
        Some(&program(&ManaCost::parse("UR")).unwrap())
    );
    assert!(matches!(&scene.nodes[0].data, NodeData::Player(p) if p.payer == 1));
    let space = game.action_space().unwrap();
    assert_eq!(scene.offers.len(), 2);
    for (offer, color) in scene.offers.iter().zip(["U", "R"]) {
        let [operand] = &offer.operands[..] else {
            panic!("one mana output");
        };
        let Action::ChooseMode { mode, .. } = space.actions[offer.action] else {
            panic!("native mana choice");
        };
        assert_eq!(["U", "R"][mode], color);
        assert_eq!(offer.focus, [source_node]);
        assert_eq!(operand.role, OfferRole::AddMana.word());
        assert_eq!(operand.program, program(&Mana::parse(color)).unwrap());
    }
}

pub(crate) fn check_trigger_reference(scene: &Scene, definition: CardDefId) {
    let [(source, cause)] = links(scene, EdgeRole::TriggeredBy)[..] else {
        panic!("one visible event subject");
    };
    assert_eq!(scene.offers[0].focus, [source]);
    assert!(matches!(&scene.nodes[cause].data, NodeData::Card(card) if card.zone == 0));
    assert_eq!(scene.nodes[cause].definition, Some(definition.0));
}

pub(crate) fn check_execution_choice(
    game: &Game,
    case: &str,
    choice: i32,
    first: PermanentId,
    second: PermanentId,
) {
    let scene = project(game).unwrap();
    let prompt = scene.nodes.len() - 1;
    let viewer = game.action_space().unwrap().player.unwrap();
    let words = nodes::words();
    let columns: HashMap<_, _> = nodes::columns().into_iter().collect();
    for node in &scene.nodes {
        let kind = node.data.kind().word();
        assert!(words.contains(&kind));
        for text in &node.programs {
            for missing in crate::agent::record_vocabulary::missing_program_tokens(text) {
                assert!(words.contains(&missing), "{case}: unadmitted {missing:?}");
            }
        }
        assert_eq!(node.data.values().len(), columns[&kind].len());
    }
    assert_eq!(scene.prompt_kind, PromptKind::Modes.word());
    let [empty, gain] = scene.offers.as_slice() else {
        panic!("two native mode offers")
    };
    for (offer, effects) in [(empty, vec![]), (gain, vec![Effect::gain_life(2)])] {
        let [bullet] = offer.operands.as_slice() else {
            panic!("one mode")
        };
        assert_eq!(bullet.role, OfferRole::Bullet.word());
        assert_eq!(bullet.program, program(&effects).unwrap());
        assert!(offer.focus.is_empty());
    }
    let link = |source, role: EdgeRole| {
        let mut matching = scene
            .edges
            .iter()
            .filter(|a| a.source == source && a.role == role.word());
        let edge = matching.next().expect("missing public operand");
        assert!(matching.next().is_none());
        edge
    };
    let about = link(prompt, EdgeRole::About).target;
    let (node, proposed) = if matches!(case, "counter_cause" | "token_count") {
        (
            link(prompt, EdgeRole::Resolves).target,
            Some(&scene.nodes[prompt].programs[0]),
        )
    } else {
        (about, None)
    };
    let resolving = &scene.nodes[node];
    assert!(matches!(&resolving.data, NodeData::Resolving(_)));
    let subject = if choice == 0 { first } else { second };
    // Join the exact battlefield occurrence. Both Gray Ogres have the same printing.
    let permanent_node = |id| {
        let ids = [viewer, game.next_player(viewer)]
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        let nodes = scene
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(r.data, NodeData::Permanent(_)));
        ids.zip(nodes)
            .find_map(|(p, (node, _))| (p == id).then_some(node))
            .unwrap()
    };
    let mut branch = game.clone();
    let action = branch.action_space().unwrap().actions[empty.action].clone();
    branch.execute_decision_action(&action).unwrap();
    match case {
        "selected" => {
            assert_eq!(
                link(node, EdgeRole::Selected).target,
                permanent_node(subject)
            );
            assert_eq!(
                resolving.programs,
                [program(&[Effect::Tap {
                    what: ObjectSelector::Selected
                }])
                .unwrap()]
            );
            assert!(branch.state.permanents[subject].as_ref().unwrap().tapped);
        }
        "iteration" => {
            let edge = link(node, EdgeRole::RemainingTarget);
            assert_eq!(edge.target, permanent_node(subject));
            let (start, end) = edge.span.unwrap();
            assert_eq!(edge.operand, 0);
            assert_eq!(
                resolving.programs[0][start..end],
                program(&[Effect::Tap {
                    what: ObjectSelector::Targets(TargetSpec::Creature)
                }])
                .unwrap()
            );
            assert!(branch.state.permanents[subject].as_ref().unwrap().tapped);
        }
        "completion" => {
            let word = if choice == 0 {
                "GameEvent::Scried"
            } else {
                "GameEvent::Surveilled"
            };
            assert!(resolving
                .programs
                .contains(&vec![(TokenKind::Variant as u16, name_value(word))]));
            assert!(
                matches!(&scene.nodes[link(node, EdgeRole::CompletesFor).target].data, NodeData::Player(p) if p.is_viewer == 1)
            );
            assert!(branch.drain_events().iter().any(|e| match e {
                GameEvent::Scried { player } => choice == 0 && *player == viewer,
                GameEvent::Surveilled { player } => choice == 1 && *player == viewer,
                _ => false,
            }));
        }
        "counter_cause" => {
            assert_eq!(about, permanent_node(first));
            let cause = if choice == 0 {
                EventCause::Effect
            } else {
                EventCause::TurnAction
            };
            let mut terms = vec![EventWord::CounterChange.word()];
            terms.extend(program(&(CounterKind::PlusOnePlusOne, 1, cause, false)).unwrap());
            assert_eq!(*proposed.unwrap(), terms);
            assert_eq!(
                branch.state.permanents[first]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::PlusOnePlusOne),
                1
            );
        }
        "token_count" => {
            assert!(matches!(&scene.nodes[about].data, NodeData::Player(p) if p.is_viewer == 1));
            let food = default_content_pack().token_id("token.food").unwrap();
            assert_eq!(
                *proposed.unwrap(),
                [
                    EventWord::CreateTokens.word(),
                    (TokenKind::DefinitionRef as u16, food.0 as i32),
                    (TokenKind::Integer as u16, choice + 1)
                ]
            );
            assert_eq!(
                branch.iter_battlefield_permanents(viewer).count(),
                (choice + 1) as usize
            );
        }
        "departed_source" => {
            assert_eq!(
                resolving.definition,
                default_content_pack()
                    .definition_id("Gray Ogre")
                    .map(|id| id.0)
            );
            assert!(resolving
                .programs
                .contains(&program(&(EffectValue::SourcePower, 2 + choice)).unwrap()));
            assert_eq!(
                branch.state.players[viewer.0].life - game.state.players[viewer.0].life,
                2 + choice
            );
        }
        _ => panic!("unknown execution witness {case}"),
    }
}

#[test]
fn effect_execution_borrowed_abilities_bind_the_exiled_printing() {
    let ogre = default_content_pack().definition_id("Gray Ogre").unwrap();
    for (definition, reference) in [
        (ogre, (TokenKind::DefinitionRef as u16, ogre.0 as i32)),
        (CardDefId::ANONYMOUS, (TokenKind::Null as u16, 0)),
    ] {
        assert_eq!(
            instructions::effect_program(&[Effect::HaveAbilitiesOf { definition }]).unwrap(),
            [
                (
                    TokenKind::Variant as u16,
                    name_value("Effect::HaveAbilitiesOf")
                ),
                reference
            ],
        );
    }
}
