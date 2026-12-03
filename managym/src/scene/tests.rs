//! Read the live execution witnesses through the same Scene used by Env.
use super::*;
use crate::{
    flow::{event::GameEvent, proposed_event::EventCause},
    state::{
        ability::{EffectValue, ObjectSelector, TargetSpec},
        game_object::PermanentId,
        permanent::CounterKind,
    },
};

pub(crate) fn check_execution_choice(
    game: &Game,
    case: &str,
    choice: i32,
    first: PermanentId,
    second: PermanentId,
) {
    let scene = project(game).unwrap();
    let prompt = scene.rows.len() - 1;
    let viewer = game.action_space().unwrap().player.unwrap();
    let words = rows::words();
    let columns: HashMap<_, _> = rows::columns().into_iter().collect();
    for row in &scene.rows {
        let kind = row.data.kind().word();
        assert!(words.contains(&kind));
        for text in &row.programs {
            for missing in crate::agent::record_vocabulary::missing_program_tokens(text) {
                assert!(words.contains(&missing), "{case}: unadmitted {missing:?}");
            }
        }
        assert_eq!(row.data.values().len(), columns[&kind].len());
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
    let link = |source, role: ArrowRole| {
        let mut matching = scene
            .arrows
            .iter()
            .filter(|a| a.source == source && a.role == role.word());
        let arrow = matching.next().expect("missing public operand");
        assert!(matching.next().is_none());
        arrow
    };
    let about = scene.about.unwrap();
    let (row, proposed) = if matches!(case, "counter_cause" | "token_count") {
        (
            link(prompt, ArrowRole::Resolves).target,
            Some(&scene.rows[prompt].programs[0]),
        )
    } else {
        (about, None)
    };
    let resolving = &scene.rows[row];
    assert!(matches!(&resolving.data, RowData::Resolving(_)));
    let subject = if choice == 0 { first } else { second };
    // Join the exact battlefield occurrence. Both Gray Ogres have the same printing.
    let permanent_row = |id| {
        let ids = [viewer, game.next_player(viewer)]
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        let rows = scene
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(r.data, RowData::Permanent(_)));
        ids.zip(rows)
            .find_map(|(p, (row, _))| (p == id).then_some(row))
            .unwrap()
    };
    let mut branch = game.clone();
    let action = branch.action_space().unwrap().actions[empty.action].clone();
    branch.execute_decision_action(&action).unwrap();
    match case {
        "selected" => {
            assert_eq!(
                link(row, ArrowRole::Selected).target,
                permanent_row(subject)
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
            let arrow = link(row, ArrowRole::RemainingTarget);
            assert_eq!(arrow.target, permanent_row(subject));
            let (start, end) = arrow.span.unwrap();
            assert_eq!(arrow.operand, 0);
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
                matches!(&scene.rows[link(row, ArrowRole::CompletesFor).target].data, RowData::Player(p) if p.is_viewer == 1)
            );
            assert!(branch.drain_events().iter().any(|e| match e {
                GameEvent::Scried { player } => choice == 0 && *player == viewer,
                GameEvent::Surveilled { player } => choice == 1 && *player == viewer,
                _ => false,
            }));
        }
        "counter_cause" => {
            assert_eq!(about, permanent_row(first));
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
            assert!(matches!(&scene.rows[about].data, RowData::Player(p) if p.is_viewer == 1));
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
