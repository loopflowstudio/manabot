//! A waiting occurrence owns the condition it matches and the body it will run.
//! Its object operands join exact nodes already projected for the acting viewer.
use super::{
    answer, nodes::EffectNode, program, AnswerLabel, EventWord, NodeData, Program, Projection,
    SceneReadError,
};
use crate::{flow::trigger::DelayedTriggerEvent, state::ability::DelayedEvent};

/// Use the printed rule's vocabulary. The exception is earthbend, whose
/// dies-or-is-exiled watcher is created by the rules rather than printed.
fn predicate(event: &DelayedTriggerEvent) -> Result<Program, SceneReadError> {
    let printed = match event {
        DelayedTriggerEvent::Leaves {
            or_exiled: true, ..
        } => {
            return Ok(vec![EventWord::DiesOrIsExiled.word()]);
        }
        DelayedTriggerEvent::Leaves { .. } => DelayedEvent::Dies,
        DelayedTriggerEvent::CreatureDies => DelayedEvent::CreatureDies,
        DelayedTriggerEvent::EndStep { your_turn, on_turn } => DelayedEvent::EndStep {
            your_turn: *your_turn,
            next_turn: on_turn.is_some(),
        },
        DelayedTriggerEvent::Upkeep => DelayedEvent::Upkeep,
        DelayedTriggerEvent::YouCastSpell(filter) => DelayedEvent::YouCastSpell(filter.clone()),
        DelayedTriggerEvent::TappedForMana(filter) => DelayedEvent::TappedForMana(filter.clone()),
        DelayedTriggerEvent::Whenever(condition) => DelayedEvent::Whenever(condition.clone()),
    };
    program(&printed)
}

impl Projection<'_> {
    pub(super) fn delayed_triggers(&mut self) -> Result<(), SceneReadError> {
        let game = self.game;
        for trigger in &game.state.delayed_triggers {
            let object = trigger.source_object();
            let definition = if game.state.live(object).is_some() {
                game.visible_reference(object, self.viewer)
                    .definition
                    .map(crate::state::card::CardDefId)
            } else {
                game.observed_source_definition(object)
            };
            let node = self.node(
                NodeData::Effect(EffectNode {
                    viewer_controls: (trigger.controller == self.viewer).into(),
                    ..EffectNode::default()
                }),
                definition,
                trigger.effects.projection().tokens.clone(),
            );
            let programs = &mut self.nodes[node].programs;
            programs.push(predicate(&trigger.event)?);
            programs.push(program(&trigger.frequency)?);
            programs.push(program(&trigger.expiry)?);
            if let DelayedTriggerEvent::Leaves { watched, .. } = trigger.event {
                self.object_edge(node, watched, answer(AnswerLabel::Watched));
            }
            for binding in &trigger.remembered {
                self.object_edge(node, binding.object, answer(AnswerLabel::Remembered));
            }
        }
        Ok(())
    }
}
