//! A waiting occurrence owns the condition it matches and the body it will run.
//! Its object operands join exact rows already projected for the acting viewer.
use super::{program, rows::Watcher, Arrow, ArrowRole, EventWord, Program, Projection, RowData};
use crate::{
    agent::action::AgentError, flow::trigger::DelayedTriggerEvent, state::ability::DelayedEvent,
    state::game_object::ObjectId,
};

/// Use the printed rule's vocabulary. The exception is earthbend, whose
/// dies-or-is-exiled watcher is created by the rules rather than printed.
fn predicate(event: &DelayedTriggerEvent) -> Result<Program, AgentError> {
    let printed = match event {
        DelayedTriggerEvent::Leaves {
            or_exiled: true, ..
        } => {
            return Ok(vec![EventWord::DiesOrIsExiled.word()]);
        }
        DelayedTriggerEvent::Leaves { .. } => DelayedEvent::Dies,
        DelayedTriggerEvent::CreatureDies => DelayedEvent::CreatureDies,
        DelayedTriggerEvent::EndStep { your_turn } => DelayedEvent::EndStep {
            your_turn: *your_turn,
        },
        DelayedTriggerEvent::Upkeep => DelayedEvent::Upkeep,
        DelayedTriggerEvent::YouCastSpell(filter) => DelayedEvent::YouCastSpell(filter.clone()),
        DelayedTriggerEvent::Whenever(condition) => DelayedEvent::Whenever(condition.clone()),
    };
    program(&printed)
}

impl Projection<'_> {
    pub(super) fn delayed_triggers(&mut self) -> Result<(), AgentError> {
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
            let row = self.row(
                RowData::DelayedTrigger(Watcher {
                    viewer_controls: (trigger.controller == self.viewer).into(),
                }),
                definition,
                trigger.effects.projection().tokens.clone(),
            );
            let programs = &mut self.scene.rows[row].programs;
            programs.push(predicate(&trigger.event)?);
            programs.push(program(&trigger.frequency)?);
            programs.push(program(&trigger.expiry)?);
            if let DelayedTriggerEvent::Leaves { watched, .. } = trigger.event {
                self.object_arrow(row, watched, ArrowRole::Watches);
            }
            for binding in &trigger.remembered {
                self.object_arrow(row, binding.object, ArrowRole::Remembers);
            }
        }
        Ok(())
    }

    fn object_arrow(&mut self, source: usize, object: ObjectId, role: ArrowRole) {
        if let Some(&target) = self.cards.get(&object) {
            self.scene.arrows.push(Arrow {
                role: role.word(),
                source,
                target,
                instruction: vec![],
                operand: 0,
            });
        }
    }
}
