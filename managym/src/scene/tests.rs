//! Read directed engine positions through the same Scene used by Env.
use super::*;
use crate::{
    agent::action::Action,
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, TokenKind},
    },
    flow::{event::GameEvent, proposed_event::EventCause},
    state::{
        ability::{Effect, EffectValue, ObjectSelector, TargetSpec},
        card::CardDefId,
        game_object::{ObjectId, PermanentId},
        mana::{Mana, ManaCost},
        permanent::CounterKind,
    },
};

fn offers(scene: &Scene) -> impl Iterator<Item = &Edge> {
    scene.edges.iter().filter(|edge| edge.offered.is_some())
}

fn answers<'a>(scene: &'a Scene, label: &str) -> impl Iterator<Item = &'a Edge> {
    let label = field(label);
    scene.edges.iter().filter(move |edge| {
        edge.offered.is_none()
            && edge.kind == variant("Edge::Answers")
            && edge.label.map(AnswerLabel::word) == Some(label)
    })
}

fn ask_text(scene: &Scene) -> &[(u16, i32)] {
    let ask = &scene.ask;
    &scene.nodes[ask.holder].programs[ask.span.text][ask.span.start..ask.span.end]
}

#[test]
fn concealed_manifest_has_the_same_scene_for_different_printings() {
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    let deck = BTreeMap::from([("Forest".into(), 20), ("Youthful Knight".into(), 20)]);
    let mut root = Game::new(
        vec![
            PlayerConfig::new("owner", deck.clone()),
            PlayerConfig::new("viewer", deck),
        ],
        609,
        false,
    );
    root.keep_opening_hands();
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    root.scenario_clear_hand(owner);
    let views = ["Forest", "Youthful Knight"].map(|name| {
        let mut game = root.clone();
        let object = game
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .iter()
            .copied()
            .find(|object| game.state[*object].name == name)
            .unwrap();
        game.manifest(object, owner);
        game.publish_action_space(game.priority_action_space(viewer));
        let scene = project(&game).unwrap();
        let [face] = scene
            .nodes
            .iter()
            .filter(|node| matches!(&node.data, NodeData::Object(data) if data.face_down == 1))
            .collect::<Vec<_>>()[..]
        else {
            panic!("expected one face-down permanent");
        };
        assert_eq!(face.definition, None);
        let [characteristics] = face.programs.as_slice() else {
            panic!("expected the public characteristics program");
        };
        assert!(characteristics.contains(&variant("CardType::Creature")));
        assert!(!characteristics.contains(&variant("CardType::Land")));
        assert!(!characteristics.contains(&variant("Keyword::first_strike")));
        scene
    });
    assert_eq!(views[0], views[1]);
}

pub(crate) fn check_trigger_causes(scene: &Scene, event_depths: &[i32]) {
    let ordering = ask_text(scene) == [variant("Rule::Triggers")];
    let occurrences: Vec<_> = if ordering {
        offers(scene).map(|offer| offer.target).collect()
    } else {
        assert_eq!(ask_text(scene), [variant("Rule::Priority")]);
        scene
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(node, row)| {
                matches!(&row.data, NodeData::Effect(a) if a.stack_depth > 0).then_some(node)
            })
            .collect()
    };
    assert_eq!(occurrences.len(), event_depths.len());
    let spell = |depth| {
        scene
            .nodes
            .iter()
            .position(|row| matches!(&row.data, NodeData::Object(s) if s.stack_depth == depth))
            .unwrap()
    };
    let source = spell(if ordering { 2 } else { 5 });
    let expected: Vec<_> = occurrences
        .iter()
        .copied()
        .zip(event_depths.iter().map(|&depth| spell(depth)))
        .collect();
    let mut causes: Vec<_> = answers(scene, "context")
        .map(|edge| (edge.source, edge.target))
        .collect();
    causes.sort_unstable();
    assert_eq!(causes, expected);
    assert_eq!(
        links(scene, variant("Edge::Source")),
        occurrences
            .iter()
            .map(|&node| (node, source))
            .collect::<Vec<_>>()
    );
    assert!(occurrences
        .windows(2)
        .all(|pair| scene.nodes[pair[0]].programs == scene.nodes[pair[1]].programs));
}

fn links(scene: &Scene, kind: (u16, i32)) -> Vec<(usize, usize)> {
    let mut pairs: Vec<_> = scene
        .edges
        .iter()
        .filter(|edge| edge.kind == kind)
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
    let holder = scene.ask.holder;
    let mut expected = vec![variant("Effect::AddMana")];
    expected.extend(program(&Mana::parse("UR")).unwrap());
    assert_eq!(ask_text(&scene), expected);
    assert_eq!(
        scene.nodes[holder].definition,
        Some(game.state[source].definition_id.0)
    );
    let context = |label| {
        let [edge] = answers(&scene, label)
            .filter(|edge| edge.source == holder)
            .collect::<Vec<_>>()[..]
        else {
            panic!("expected one {label} answer")
        };
        edge.target
    };
    assert_eq!(
        scene.nodes[context("context")].definition,
        Some(game.state[tapped].definition_id.0)
    );
    let payment = &scene.nodes[context("payment")];
    assert_eq!(payment.definition, Some(subject.0));
    assert_eq!(
        payment.programs.last(),
        Some(&program(&ManaCost::parse("UR")).unwrap())
    );
    let space = game.action_space().unwrap();
    assert_eq!(offers(&scene).count(), 2);
    for (offer, color) in offers(&scene).zip(["U", "R"]) {
        let Action::ChooseMode { mode, .. } = space.actions[offer.offered.unwrap()] else {
            panic!("native mana choice");
        };
        assert_eq!(["U", "R"][mode], color);
        assert_eq!((offer.source, offer.target), (holder, holder));
        assert_eq!(offer.literal, program(&Mana::parse(color)).unwrap());
    }
}

pub(crate) fn check_trigger_reference(scene: &Scene, definition: CardDefId) {
    let [edge] = answers(scene, "context").collect::<Vec<_>>()[..] else {
        panic!("one visible event subject");
    };
    let (source, cause) = (edge.source, edge.target);
    assert_eq!(offers(scene).next().unwrap().target, source);
    assert!(matches!(&scene.nodes[cause].data, NodeData::Object(card) if card.zone == 0));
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
    let holder = scene.ask.holder;
    let viewer = game.action_space().unwrap().player.unwrap();
    let words = vocabulary_words();
    let columns: std::collections::HashMap<_, _> = nodes::columns().into_iter().collect();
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
    assert_eq!(ask_text(&scene)[0], variant("Effect::Modal"));
    let [empty, gain] = offers(&scene).collect::<Vec<_>>()[..] else {
        panic!("two native mode offers")
    };
    for (offer, effects) in [(empty, vec![]), (gain, vec![Effect::gain_life(2)])] {
        assert_eq!(offer.literal, program(&effects).unwrap());
        assert_eq!((offer.source, offer.target), (holder, holder));
    }
    let link = |source, label| {
        let mut matching = answers(&scene, label).filter(|edge| edge.source == source);
        let edge = matching.next().expect("missing public operand");
        assert!(matching.next().is_none());
        edge
    };
    let (node, proposed) = if matches!(case, "counter_cause" | "token_count") {
        (
            link(holder, "resolving").target,
            Some(&ask_text(&scene)[1..]),
        )
    } else {
        (holder, None)
    };
    let resolving = &scene.nodes[node];
    assert!(matches!(&resolving.data, NodeData::Effect(_)));
    let subject = if choice == 0 { first } else { second };
    // Join the exact battlefield occurrence. Both Gray Ogres have the same printing.
    let permanent_node = |id| {
        let ids = [viewer, game.next_player(viewer)]
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        let nodes = scene.nodes
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(&r.data, NodeData::Object(o) if o.zone == crate::state::zone::ZoneType::Battlefield as i32 + 1));
        ids.zip(nodes)
            .find_map(|(p, (node, _))| (p == id).then_some(node))
            .unwrap()
    };
    let mut branch = game.clone();
    let action = branch.action_space().unwrap().actions[empty.offered.unwrap()].clone();
    branch.execute_decision_action(&action).unwrap();
    match case {
        "selected" => {
            assert_eq!(link(node, "selected").target, permanent_node(subject));
            assert_eq!(
                resolving.programs[0],
                program(&[Effect::Tap {
                    what: ObjectSelector::Selected
                }])
                .unwrap()
            );
            assert!(branch.state.permanents[subject].as_ref().unwrap().tapped);
        }
        "iteration" => {
            let edge = link(node, "remaining");
            assert_eq!(edge.target, permanent_node(subject));
            let span = edge.span.as_ref().unwrap();
            assert_eq!(edge.slot, 0);
            assert_eq!(
                resolving.programs[span.text][span.start..span.end],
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
                matches!(&scene.nodes[link(node, "player").target].data, NodeData::Player(p) if p.is_viewer == 1)
            );
            assert!(branch.drain_events().iter().any(|e| match e {
                GameEvent::Scried { player } => choice == 0 && *player == viewer,
                GameEvent::Surveilled { player } => choice == 1 && *player == viewer,
                _ => false,
            }));
        }
        "counter_cause" => {
            assert_eq!(holder, permanent_node(first));
            let cause = if choice == 0 {
                EventCause::Effect
            } else {
                EventCause::TurnAction
            };
            let mut terms = vec![EventWord::CounterChange.word()];
            terms.extend(program(&(CounterKind::PlusOnePlusOne, 1, cause, false)).unwrap());
            assert_eq!(proposed.unwrap(), terms);
            assert_eq!(
                branch.state.permanents[first]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::PlusOnePlusOne),
                1
            );
        }
        "token_count" => {
            assert!(matches!(&scene.nodes[holder].data, NodeData::Player(p) if p.is_viewer == 1));
            let food = default_content_pack().token_id("token.food").unwrap();
            assert_eq!(
                proposed.unwrap(),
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
