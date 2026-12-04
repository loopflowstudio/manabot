//! Public work that resumes after a choice during resolution.
use super::{
    answer, instructions::effect_program, nodes::EffectNode, number, program, target_amount,
    AnswerLabel, EdgeKind, EventWord, NodeData, Program, Projection, SceneReadError,
};
use crate::{
    cards::tokens::{name_value, TokenKind},
    flow::{
        decision::{Decision, EffectFrame, FrameCompletion, ResolutionRef, ResolutionTarget},
        event::GameEvent,
    },
    state::{
        ability::{Aggregate, ContextRead, Effect, ObjectProperty, ObjectSelector},
        game_object::Target,
        zone::ZoneType,
    },
};

/// These instructions use the target bound before resolution.
fn uses_target(effects: &[Effect]) -> bool {
    effects.iter().any(|effect| effect.target_spec().is_some())
}

impl Projection<'_> {
    /// A cast or replacement can own the prompt while the ability resolves.
    pub(super) fn link_resolving_ability(&mut self, holder: usize) {
        let state = &self.game.state;
        for part in state
            .cast_caller
            .as_deref()
            .into_iter()
            .chain(state.suspended_decision.as_ref())
            .flat_map(|suspended| suspended.continuation())
        {
            let ResolutionRef::Frame(EffectFrame {
                completion: FrameCompletion::Ability(id),
                ..
            }) = part
            else {
                continue;
            };
            if let Some(&ability) = self.targets.get(&Target::StackAbility(*id)) {
                self.edge(holder, ability, answer(AnswerLabel::Ability));
            }
        }
    }

    /// Edges address spans in the occurrence's first program. Each inserted
    /// list has its own rules-token delimiters.
    pub(super) fn instruction_span(&mut self, node: usize, text: Program) -> (usize, usize) {
        let programs = &mut self.nodes[node].programs;
        if programs.is_empty() {
            programs.push(text);
            return (0, programs[0].len());
        }
        let body = &mut programs[0];
        let start = body.len();
        body.extend(text);
        (start, body.len())
    }

    fn resolution_target(
        &mut self,
        node: usize,
        span: (usize, usize),
        label: AnswerLabel,
        slot: ResolutionTarget,
        operand: usize,
    ) {
        let target = self.target(slot.target);
        let edge = self.instruction_edge(node, span, answer(label), target, operand);
        if let Some(amount) = target_amount(slot.share, slot.division) {
            edge.literal.extend(number(amount));
        }
    }

    pub(super) fn resolving_choice(
        &mut self,
        frame: &EffectFrame,
        choice: &Decision,
    ) -> Result<usize, SceneReadError> {
        let node = self.resolving_node(frame, choice)?;
        // A move that only reorders a library asks its order beside an
        // empty batch; only a pending event is the prompt.
        if frame
            .batch
            .as_ref()
            .is_some_and(|batch| batch.cursor < batch.events.len())
        {
            self.event_prompt(frame)?;
            self.context.push((answer(AnswerLabel::Resolving), node));
        } else {
            self.ask_on(node);
        }
        Ok(node)
    }

    pub(super) fn resolving_node(
        &mut self,
        frame: &EffectFrame,
        choice: &Decision,
    ) -> Result<usize, SceneReadError> {
        let game = self.game;
        let source = frame.source_ref().or(frame.source());
        let definition = source.and_then(|id| game.visible_reference(id, self.viewer).definition);
        let node = self.node(
            NodeData::Effect(EffectNode {
                viewer_controls: (frame.controller == self.viewer).into(),
                ..EffectNode::default()
            }),
            definition.map(crate::state::card::CardDefId),
            Vec::new(),
        );
        // Bind any branch using the current target to its offered instructions.
        for (_, effects) in choice
            .instructions()
            .filter(|(_, effects)| uses_target(effects))
        {
            let span = self.instruction_span(node, effect_program(effects)?);
            for slot in frame.active_targets() {
                self.resolution_target(node, span, AnswerLabel::Target, slot, 0);
            }
        }
        let iteration = frame
            .iteration
            .as_ref()
            .filter(|it| !it.remaining.is_empty());
        if let Some(it) = iteration {
            let span = self.instruction_span(node, program(&it.effects)?);
            for (operand, slot) in it.remaining.iter().enumerate().filter(|(_, s)| s.legal) {
                self.resolution_target(node, span, AnswerLabel::Remaining, *slot, operand);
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
                    let span = self.instruction_span(node, effect_program(effects)?);
                    if uses_target(effects) {
                        for slot in frame
                            .targets
                            .iter()
                            .filter(|s| s.legal && s.requirement == requirement)
                        {
                            self.resolution_target(node, span, AnswerLabel::Target, *slot, 0);
                        }
                    }
                    if actor != frame.controller {
                        let player = self.target(Target::Player(actor));
                        self.instruction_edge(
                            node,
                            span,
                            answer(AnswerLabel::Controller),
                            player,
                            0,
                        );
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
            let value = ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
            self.nodes[node]
                .programs
                .push(program(&(&value, game.effect_value(&value, frame)))?);
        }
        if let Some(object) = source {
            self.object_edge(node, object, (EdgeKind::Source, None));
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
                self.object_edge(node, object, answer(AnswerLabel::Selected));
            }
        }
        match &frame.completion {
            FrameCompletion::Event { event, .. } => {
                let (event, player) = match event {
                    GameEvent::Scried { player } => ("GameEvent::Scried", player),
                    GameEvent::Surveilled { player } => ("GameEvent::Surveilled", player),
                    GameEvent::LibrarySearched { player } => ("GameEvent::LibrarySearched", player),
                    _ => return Err(SceneReadError::projection("unknown operation completion")),
                };
                self.nodes[node]
                    .programs
                    .push(vec![(TokenKind::Variant as u16, name_value(event))]);
                let player = self.target(Target::Player(*player));
                self.edge(node, player, answer(AnswerLabel::Player));
            }
            FrameCompletion::TurnFaceUp(_) => {
                self.nodes[node]
                    .programs
                    .push(vec![EventWord::TurnsFaceUp.word()]);
            }
            _ => {}
        }
        Ok(node)
    }
}
