//! Public work that resumes after a choice during resolution.
use super::{
    instructions::effect_program, program, rows::Controlled, AgentError, ArrowRole, Program,
    Projection, RowData,
};
use crate::{
    cards::tokens::{name_value, TokenKind},
    flow::{
        decision::{Decision, EffectFrame, FrameCompletion},
        event::GameEvent,
    },
    state::{
        ability::{ContextRead, Effect, EffectValue},
        game_object::Target,
        zone::ZoneType,
    },
};

/// These instructions use the target bound before resolution. The runtime
/// placement verb inherits the target of OwnerPutsIntoLibrary.
fn uses_target(effects: &[Effect]) -> bool {
    effects.iter().any(|effect| {
        effect.target_spec().is_some() || matches!(effect, Effect::PlaceTargetInLibrary { .. })
    })
}

impl Projection<'_> {
    /// Arrows address spans in the occurrence's first program. Each inserted
    /// list has its own rules-token delimiters.
    pub(super) fn instruction_span(&mut self, row: usize, text: Program) -> (usize, usize) {
        let programs = &mut self.scene.rows[row].programs;
        if programs.is_empty() {
            programs.push(text);
            return (0, programs[0].len());
        }
        let body = &mut programs[0];
        let start = body.len();
        body.extend(text);
        (start, body.len())
    }

    pub(super) fn resolving_choice(
        &mut self,
        frame: &EffectFrame,
        choice: &Decision,
    ) -> Result<usize, AgentError> {
        let game = self.game;
        let source = frame.source_ref().or(frame.source());
        let definition = source.and_then(|id| game.visible_reference(id, self.viewer).definition);
        let row = self.row(
            RowData::Resolving(Controlled {
                viewer_controls: (frame.controller == self.viewer).into(),
            }),
            definition.map(crate::state::card::CardDefId),
            Vec::new(),
        );
        // Bind any branch using the current target to its offered instructions.
        for (_, effects) in choice
            .instructions()
            .filter(|(_, effects)| uses_target(effects))
        {
            let span = self.instruction_span(row, effect_program(effects)?);
            for slot in frame.active_targets() {
                let target = self.target(slot.target);
                self.instruction_arrow(row, span, ArrowRole::Target, target, 0);
            }
        }
        let iteration = frame
            .iteration
            .as_ref()
            .filter(|it| !it.remaining.is_empty());
        if let Some(it) = iteration {
            let span = self.instruction_span(row, program(&it.effects)?);
            for (operand, slot) in it.remaining.iter().enumerate().filter(|(_, s)| s.legal) {
                let target = self.target(slot.target);
                self.instruction_arrow(row, span, ArrowRole::RemainingTarget, target, operand);
            }
        }
        // The rules lower clauses and player scopes into switches in the
        // queue. Use those switches to bind each instruction to its subjects.
        let mut requirement = frame.active_requirement;
        let mut actor = frame.controller;
        for effect in &frame.queue {
            match effect {
                Effect::SelectTargetRequirement { index } => requirement = *index,
                Effect::RestoreController(player) => actor = *player,
                _ => {
                    let effects = std::slice::from_ref(effect);
                    let span = self.instruction_span(row, effect_program(effects)?);
                    if uses_target(effects) {
                        for slot in frame
                            .targets
                            .iter()
                            .filter(|s| s.legal && s.requirement == requirement)
                        {
                            let target = self.target(slot.target);
                            self.instruction_arrow(row, span, ArrowRole::Target, target, 0);
                        }
                    }
                    if actor != frame.controller {
                        let player = self.target(Target::Player(actor));
                        self.instruction_arrow(row, span, ArrowRole::ActsFor, player, 0);
                    }
                }
            }
        }
        // Read the same value as the resolving instruction, including the
        // source's last known power after it leaves the battlefield.
        let reads = |read: ContextRead| {
            read.in_effects(&frame.queue)
                || iteration.is_some_and(|it| read.in_effects(&it.effects))
                || choice
                    .instructions()
                    .any(|(_, effects)| read.in_effects(effects))
        };
        if source.is_some() && reads(ContextRead::SourcePower) {
            let value = EffectValue::SourcePower;
            self.scene.rows[row]
                .programs
                .push(program(&(&value, game.effect_value(&value, frame)))?);
        }
        if let Some(object) = source {
            self.object_arrow(row, object, ArrowRole::Source);
        }
        if !frame.selected.is_empty()
            && reads(ContextRead::Selected)
            && (frame.selected_revealed
                || frame.selected_from.as_ref().is_none_or(|from| {
                    !matches!(from.zone, ZoneType::Library | ZoneType::Hand)
                        || game.shares_information(self.viewer, from.owner)
                }))
        {
            for &object in &frame.selected {
                self.object_arrow(row, object, ArrowRole::Selected);
            }
        }
        if let FrameCompletion::Event { event, .. } = &frame.completion {
            let (event, player) = match event {
                GameEvent::Scried { player } => ("GameEvent::Scried", player),
                GameEvent::Surveilled { player } => ("GameEvent::Surveilled", player),
                GameEvent::LibrarySearched { player } => ("GameEvent::LibrarySearched", player),
                _ => return Err(AgentError("unknown Scene operation completion".into())),
            };
            self.scene.rows[row]
                .programs
                .push(vec![(TokenKind::Variant as u16, name_value(event))]);
            let player = self.target(Target::Player(*player));
            self.arrow(row, player, ArrowRole::CompletesFor);
        }
        if frame.batch.is_some() {
            self.event_prompt(frame)?;
            self.prompt_arrows.push((ArrowRole::Resolves, row));
        } else {
            self.scene.about = Some(row);
        }
        Ok(row)
    }
}
