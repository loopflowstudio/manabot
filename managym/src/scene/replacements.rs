//! Public event proposals and the choices that must finish before they commit.
use super::{
    instructions::effect_program, number, offers::unsupported, program, EdgeRole, EventWord,
    OfferRole, Program, Projection, PromptKind, Word,
};
use crate::{
    agent::action::{Action, AgentError},
    cards::{
        content_pack::default_content_pack,
        names::{NameOption, NameScope, NameVocabulary},
        tokens::{definition_tokens, name_value, TokenKind},
    },
    flow::{
        decision::{AfterNaming, Decision, EffectFrame, FrameCompletion},
        proposed_event::{
            DiscardCause, EventBatch, EventBinding, MemberQuestion, ProposedDamageTarget,
            ProposedEvent, ReplacementCandidate, TokenSource, ZoneEntry,
        },
    },
    state::{
        ability::Effect,
        card::{EntryChoiceKind, GraveyardMover, Redirect, ReplacementEffect},
        game_object::{ObjectId, Target},
        mana::Color,
        permanent::EntryChoice,
        subtype::creature_type_names,
        zone::ZoneType,
    },
};

pub(super) fn exile_instead_of_graveyard() -> Result<Program, AgentError> {
    program(&ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::This,
        to: Redirect::Exile,
    })
}

pub(super) fn name_text(name: &str) -> Word {
    (TokenKind::Text as u16, name_value(name))
}

/// A name shares the card embedding when it has a definition. Installed
/// inset names can stand on their own. Test-only names have no learned row.
pub(super) fn name_word(name: &str, installed: &NameVocabulary) -> Word {
    match installed.find(name) {
        Some(candidate) => candidate.definition.map_or_else(
            || name_text(name),
            |definition| (TokenKind::DefinitionRef as u16, definition.0 as i32),
        ),
        None => (TokenKind::Null as u16, 0),
    }
}

/// A copy carries the values captured by its creating instruction. There may
/// be no permanent left to point to when the creation asks for an order.
fn token_program(source: &TokenSource) -> Result<Program, AgentError> {
    let pack = default_content_pack();
    let word = |d: crate::state::card::CardDefId| (TokenKind::DefinitionRef as u16, d.0 as i32);
    match source {
        TokenSource::Registered(key) => {
            let definition = pack
                .token_id(key)
                .ok_or_else(|| AgentError(format!("unknown Scene token {key}")))?;
            Ok(vec![word(definition)])
        }
        TokenSource::Copy { values, exceptions } => {
            let mut text = vec![EventWord::TokenCopy.word()];
            if let Some(d) = values.definition_id.and_then(|d| d.catalog_id()) {
                text.push(word(d));
            }
            if let Some(faces) = &values.faces {
                text.extend([word(faces.front.0), word(faces.back.0)]);
            }
            // An ordinary printing is already in the catalog. Inline the
            // captured characteristics only for anonymous or modified faces.
            let printed = values.definition_id.and_then(|d| pack.definition(d));
            if printed.is_none_or(|node| node.printed != values.definition.printed) {
                text.extend(
                    definition_tokens(&values.definition, pack)
                        .map_err(|e| AgentError(e.to_string()))?
                        .into_iter()
                        .map(|(k, v)| (k as u16, v)),
                );
            }
            text.extend(program(exceptions)?);
            Ok(text)
        }
    }
}

impl Projection<'_> {
    pub(super) fn entry_answer(
        &mut self,
        node: usize,
        answer: &EntryChoice,
    ) -> Result<(), AgentError> {
        let (kind, value) = match answer {
            EntryChoice::Color(color) => (EntryChoiceKind::Color, program(color)?),
            EntryChoice::CreatureType(kind) => (EntryChoiceKind::CreatureType, program(kind)?),
            EntryChoice::CardName(name) => (
                EntryChoiceKind::CardName,
                vec![name_word(name, &default_content_pack().name_candidates())],
            ),
            EntryChoice::Opponent(seat) => {
                let opponent = self.target(Target::Player(*seat));
                self.edge(node, opponent, EdgeRole::ChosenOpponent);
                return Ok(());
            }
        };
        let mut terms = program(&kind)?;
        terms.extend(value);
        self.scene.nodes[node].programs.push(terms);
        Ok(())
    }

    /// The answers of a simultaneous move belong to their own public
    /// entrants, including tokens that have not acquired a zone yet.
    fn answered_entries(&mut self, batch: &EventBatch) -> Result<(), AgentError> {
        for pending in &batch.events {
            if let ProposedEvent::ZoneMove {
                object_id,
                from,
                to: ZoneType::Battlefield,
                entry,
            } = &pending.event
            {
                if let Some(answer) = entry.chosen.as_ref().filter(|_| !entry.is_face_down()) {
                    if let Some(node) =
                        self.move_subject(*object_id, *from, ZoneType::Battlefield, entry)
                    {
                        self.entry_answer(node, answer)?;
                        self.prompt_edges.push((EdgeRole::Selected, node));
                    }
                }
            }
        }
        Ok(())
    }

    /// Some resolving spells have left the stack list, and a damage source
    /// may already have left play. Only the viewer's reference can name it.
    fn replacement_object(&mut self, object: ObjectId) -> Option<usize> {
        if let Some(&node) = self.cards.get(&object) {
            return Some(node);
        }
        let definition = self
            .game
            .visible_reference(object, self.viewer)
            .definition?;
        let node = self.reference_node(Some(definition));
        self.cards.insert(object, node);
        Some(node)
    }

    fn move_subject(
        &mut self,
        object: ObjectId,
        from: Option<ZoneType>,
        to: ZoneType,
        entry: &ZoneEntry,
    ) -> Option<usize> {
        if from.is_some() || to != ZoneType::Battlefield || entry.is_face_down() {
            return self.replacement_object(object);
        }
        // A face-up token already allocated for entry has no previous zone.
        if let Some(&node) = self.cards.get(&object) {
            return Some(node);
        }
        let definition = self
            .game
            .state
            .entry_object(object)
            .definition_id
            .catalog_id();
        let node = self.reference_node(definition.map(|d| d.0));
        self.cards.insert(object, node);
        Some(node)
    }

    fn entry_terms(&mut self, entry: &ZoneEntry, terms: &mut Program) -> Result<(), AgentError> {
        use crate::flow::proposed_event::EntryFace;
        if entry.tapped {
            terms.push(EventWord::EntersTapped.word());
        }
        if entry.is_face_down() {
            terms.push(EventWord::EntersFaceDown.word());
        }
        match entry.face {
            EntryFace::Transformed => terms.push(EventWord::EntersTransformed.word()),
            EntryFace::ModalBack => terms.push(EventWord::EntersBackFace.word()),
            EntryFace::Melded { result, .. } => {
                terms.push((TokenKind::DefinitionRef as u16, result.0 as i32))
            }
            EntryFace::Front | EntryFace::Manifested => {}
        }
        for counter in entry.counters.iter() {
            terms.extend(program(&counter)?);
        }
        if let Some(player) = entry.controller {
            let node = self.target(Target::Player(player));
            self.prompt_edges.push((EdgeRole::EntersUnder, node));
        }
        if let Some(defender) = entry
            .attack_target
            .and_then(|t| self.game.attack_target_subject(t))
        {
            let node = self.target(defender);
            self.prompt_edges.push((EdgeRole::Attacks, node));
        }
        if let Some(node) = entry.attached_to.and_then(|id| self.replacement_object(id)) {
            self.prompt_edges.push((EdgeRole::AttachedTo, node));
        }
        Ok(())
    }

    /// The proposed event under the cursor supplies the prompt's public terms
    /// both during a replacement order and while choosing a resolving mode.
    pub(super) fn event_prompt<'frame>(
        &mut self,
        frame: &'frame EffectFrame,
    ) -> Result<&'frame ProposedEvent, AgentError> {
        let batch = frame
            .batch
            .as_ref()
            .ok_or_else(|| AgentError("missing Scene replacement batch".into()))?;
        let pending = batch
            .events
            .get(batch.cursor)
            .ok_or_else(|| AgentError("missing Scene replacement event".into()))?;
        self.answered_entries(batch)?;
        let (event, terms, recipient, source) = match &pending.event {
            ProposedEvent::Damage {
                source,
                target,
                amount,
                combat,
            } => {
                let recipient = match target {
                    ProposedDamageTarget::Player(seat) => self.target(Target::Player(*seat)),
                    ProposedDamageTarget::Object(object) => self.card(*object)?,
                };
                (
                    EventWord::Damage,
                    program(&(amount, combat))?,
                    Some(recipient),
                    *source,
                )
            }
            ProposedEvent::CounterChange {
                target,
                provenance,
                kind,
                delta,
                by,
            } => {
                if let Some(seat) = by {
                    let player = self.target(Target::Player(*seat));
                    self.prompt_edges.push((EdgeRole::PlacedBy, player));
                }
                (
                    EventWord::CounterChange,
                    program(&(kind, delta, provenance.cause, provenance.replaced))?,
                    Some(self.card(*target)?),
                    frame.source(),
                )
            }
            ProposedEvent::PlayerCounterChange {
                player,
                kind,
                delta,
            } => (
                EventWord::CounterChange,
                program(&(kind, delta))?,
                Some(self.target(Target::Player(*player))),
                frame.source(),
            ),
            ProposedEvent::LifeChange {
                player,
                delta,
                lifelink,
            } => {
                let mut terms = program(delta)?;
                if lifelink.is_some() {
                    terms.push(EventWord::Lifelink.word());
                }
                (
                    EventWord::LifeChange,
                    terms,
                    Some(self.target(Target::Player(*player))),
                    lifelink.or(frame.source()),
                )
            }
            ProposedEvent::ZoneMove {
                object_id,
                from,
                to,
                entry,
            } => {
                let mut terms = program(&(from, to))?;
                let mut source = frame.source();
                if let Some(discard) = entry.discard {
                    let (cause, player) = discard.cause_and_player();
                    source = match (discard, &frame.completion) {
                        (DiscardCause::Effect { source, .. }, _) => source,
                        (DiscardCause::Cost(_), FrameCompletion::DiscardPayment(payment)) => {
                            self.game.payment_source_object(&payment.operation)
                        }
                        _ => source,
                    };
                    terms.push(EventWord::Discard.word());
                    terms.extend(program(&cause)?);
                    if let Some(seat) = player {
                        let node = self.target(Target::Player(seat));
                        self.prompt_edges.push((EdgeRole::DiscardController, node));
                    }
                } else if pending.sacrifice.is_some() {
                    terms.push(EventWord::Sacrifice.word());
                } else if matches!(
                    batch.binding,
                    EventBinding::Destroyed | EventBinding::Milled
                ) {
                    terms.extend(program(&batch.binding)?);
                }
                self.entry_terms(entry, &mut terms)?;
                let node = self.move_subject(*object_id, *from, *to, entry);
                (EventWord::ZoneMove, terms, node, source)
            }
            ProposedEvent::CreateTokens {
                definition,
                controller,
                count,
                entry,
            } => {
                let mut terms = token_program(definition)?;
                terms.extend(program(count)?);
                self.entry_terms(entry, &mut terms)?;
                if self
                    .game
                    .tokens_enter_attacking(&batch.binding, *controller, entry)
                {
                    terms.push(EventWord::EntersAttacking.word());
                }
                (
                    EventWord::CreateTokens,
                    terms,
                    Some(self.target(Target::Player(*controller))),
                    frame.source(),
                )
            }
            ProposedEvent::Destroy { .. } | ProposedEvent::Sacrifice { .. } => {
                return Err(AgentError("unnormalized Scene replacement event".into()));
            }
        };
        if let Some(target) = recipient {
            self.prompt_edges.push((EdgeRole::About, target));
        }
        self.prompt_program.push(event.word());
        self.prompt_program.extend(terms);
        if let Some(node) = source.and_then(|object| self.replacement_object(object)) {
            self.prompt_edges.push((EdgeRole::Source, node));
        }
        Ok(&pending.event)
    }

    pub(super) fn entry_copy(
        &mut self,
        frame: &EffectFrame,
        replacement_index: usize,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let ProposedEvent::ZoneMove {
            object_id, entry, ..
        } = self.event_prompt(frame)?
        else {
            return Err(AgentError("Scene entry copy needs a zone move".into()));
        };
        self.scene.prompt_kind = PromptKind::EnterAsCopy.word();
        let replacement = self
            .game
            .printed_entry_replacements(*object_id, entry)
            .get(replacement_index)
            .ok_or_else(|| AgentError("missing Scene entry copy replacement".into()))?;
        let mut copy = vec![OfferRole::CopyPermanent.text(program(replacement)?)];
        if let Some(spell) = entry.spell.as_ref().filter(|spell| spell.x > 0) {
            copy.push(OfferRole::X.text(number(spell.x.into())));
        }
        self.offers(actions, |view, action| match action {
            Action::ChooseTarget {
                target: target @ Target::Permanent(_),
                ..
            } => Ok((copy.clone(), vec![view.target(*target)])),
            Action::Decline { .. } => Ok((vec![OfferRole::Decline.bare()], vec![])),
            _ => Err(unsupported(action)),
        })
    }

    pub(super) fn entry_attack(
        &mut self,
        frame: &EffectFrame,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        self.event_prompt(frame)?;
        self.scene.prompt_kind = PromptKind::EnterAttacking.word();
        self.offers(actions, |view, action| match action {
            Action::ChooseTarget {
                target: target @ (Target::Player(_) | Target::Permanent(_)),
                ..
            } => Ok((vec![OfferRole::Attack.bare()], vec![view.target(*target)])),
            _ => Err(unsupported(action)),
        })
    }

    pub(super) fn entry_order(
        &mut self,
        frame: &EffectFrame,
        questions: &[MemberQuestion],
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let batch = frame
            .batch
            .as_ref()
            .ok_or_else(|| AgentError("missing Scene entry batch".into()))?;
        self.answered_entries(batch)?;
        self.scene.prompt_kind = PromptKind::OrderEntryChoices.word();
        if let Some(source) = frame.source().and_then(|id| self.replacement_object(id)) {
            self.prompt_edges.push((EdgeRole::Source, source));
        }
        self.offers(actions, |view, action| {
            let Action::ChooseMode { mode, .. } = action else {
                return Err(unsupported(action));
            };
            let question = questions.get(*mode).ok_or_else(|| unsupported(action))?;
            let ProposedEvent::ZoneMove {
                object_id,
                from,
                to,
                entry,
            } = question.event(batch)
            else {
                return Err(AgentError("Scene entry order needs a zone move".into()));
            };
            let entrant = view
                .move_subject(*object_id, *from, *to, entry)
                .unwrap_or_else(|| view.reference_node(None));
            let terms = match &question.decision {
                Decision::ChooseEntryValue { question, .. }
                | Decision::NameCard {
                    after: AfterNaming::Entry { question },
                    ..
                } => program(&question.kind)?,
                _ => vec![],
            };
            Ok((vec![OfferRole::ChooseEntrant.text(terms)], vec![entrant]))
        })
    }

    pub(super) fn entry_value(
        &mut self,
        frame: &EffectFrame,
        kind: EntryChoiceKind,
        scope: NameScope,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        self.event_prompt(frame)?;
        self.scene.prompt_kind = PromptKind::ChooseEntryValue.word();
        self.prompt_program.extend(program(&kind)?);
        self.offers(actions, |view, action| {
            let Action::ChooseMode { mode, player } = action else {
                return Err(unsupported(action));
            };
            let operand = match (kind, scope.option(*mode)) {
                (EntryChoiceKind::Color, Some(NameOption::Name(row))) => {
                    OfferRole::EntryValue.text(program(&Color::COLORS[row])?)
                }
                (EntryChoiceKind::CreatureType, Some(NameOption::Name(row))) => {
                    OfferRole::EntryValue.text(program(&creature_type_names()[row])?)
                }
                (EntryChoiceKind::CreatureType, Some(NameOption::Group(group))) => {
                    let types = creature_type_names();
                    let bounds = (types[group.start], types[group.end - 1]);
                    OfferRole::EntryValueGroup.text(program(&bounds)?)
                }
                (EntryChoiceKind::Opponent, Some(NameOption::Name(_))) => {
                    let opponent = view.target(Target::Player(view.game.next_player(*player)));
                    return Ok((vec![OfferRole::EntryValue.bare()], vec![opponent]));
                }
                _ => return Err(unsupported(action)),
            };
            Ok((vec![operand], vec![]))
        })
    }

    pub(super) fn name_card(
        &mut self,
        frame: &EffectFrame,
        decision: &Decision,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let Decision::NameCard {
            after,
            names,
            scope,
            ..
        } = decision
        else {
            unreachable!("expected a naming decision");
        };
        self.scene.prompt_kind = PromptKind::NameCard.word();
        match after {
            AfterNaming::Entry { question } => {
                self.event_prompt(frame)?;
                self.prompt_program.extend(program(&question.kind)?);
            }
            AfterNaming::Exile { count } => {
                let node = self.resolving_choice(frame, decision)?;
                let text = effect_program(&[Effect::NameAndExileFromTargetPlayer {
                    count: *count,
                    artifact_only: scope.artifact_only,
                }])?;
                let span = self.instruction_span(node, text);
                if let Some(target) = self.game.present_primary_target(frame) {
                    let target = self.target(target);
                    self.instruction_edge(node, span, EdgeRole::Target, target, 0);
                }
            }
        }
        let installed = default_content_pack().name_candidates();
        self.offers(actions, |_, action| {
            let Action::ChooseMode { mode, .. } = action else {
                return Err(unsupported(action));
            };
            let operand = match names.option(*scope, *mode) {
                Some(NameOption::Group(group)) => {
                    let bounds = names.bounds(group).map(|row| {
                        name_word(
                            &names.get(row).expect("naming group bound").name,
                            &installed,
                        )
                    });
                    OfferRole::NameGroup.text(bounds.to_vec())
                }
                Some(NameOption::Name(row)) => {
                    let name = &names.get(row).expect("offered card name").name;
                    OfferRole::NameCard.text(vec![name_word(name, &installed)])
                }
                None => return Err(unsupported(action)),
            };
            Ok((vec![operand], vec![]))
        })
    }

    /// One CR 616.1 choice applies to the batch member at the engine's cursor.
    /// Only published actions are offers: a payment can exclude some candidates.
    pub(super) fn replacement_order(
        &mut self,
        frame: &EffectFrame,
        candidates: &[ReplacementCandidate],
        actions: &[Action],
    ) -> Result<(), AgentError> {
        self.event_prompt(frame)?;
        self.scene.prompt_kind = PromptKind::OrderReplacement.word();
        self.offers(actions, |view, action| {
            let Action::ChooseMode { mode, .. } = action else {
                return Err(unsupported(action));
            };
            let candidate = candidates.get(*mode).ok_or_else(|| unsupported(action))?;
            let mut operands = vec![OfferRole::ApplyReplacement.text(program(&candidate.effect)?)];
            // A resolved shield is on its recipient. Its creator may have left.
            if let Some(definition) = candidate.source_definition.and_then(|d| d.catalog_id()) {
                operands.push(
                    OfferRole::CreatedBy
                        .text(vec![(TokenKind::DefinitionRef as u16, definition.0 as i32)]),
                );
            }
            let focus = view.replacement_object(candidate.source());
            Ok((operands, focus.into_iter().collect()))
        })
    }
}
