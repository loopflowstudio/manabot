//! Public event proposals and the choices that must finish before they commit.
use super::{
    answer, choices::unsupported, instructions::effect_program, literal, number, program,
    AnswerLabel, AskTerm, EdgeKind, EventWord, NodeData, Program, Projection, SceneReadError,
    TextTerm, Word,
};
use crate::state::card::NameFilter;
use crate::{
    agent::action::Action,
    cards::{
        content_pack::default_content_pack,
        names::{NameOption, NameScope, NameVocabulary},
        tokens::{definition_tokens_unchecked, name_value, TokenKind},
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
        card::{GraveyardMover, ReplacementEffect, ReplacementZone, ValueChoiceKind},
        effect::Modification,
        game_object::{ObjectId, Target},
        mana::Color,
        permanent::ValueChoice,
        subtype::creature_type_names,
        zone::ZoneType,
    },
};

pub(super) fn exile_instead_of_graveyard() -> Result<Program, SceneReadError> {
    program(&ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::This,
        to: ReplacementZone::Exile,
        counter: None,
    })
}

/// A name is public text, even when its rules match another printing's.
/// Test-only names are outside the installed vocabulary.
pub(super) fn name_word(name: &str, installed: &NameVocabulary) -> Word {
    if installed.contains(name) {
        (TokenKind::Text as u16, name_value(name))
    } else {
        (TokenKind::Null as u16, 0)
    }
}

/// A copy carries the values captured by its creating instruction. There may
/// be no permanent left to point to when the creation asks for an order.
fn token_program(source: &TokenSource) -> Result<Program, SceneReadError> {
    let pack = default_content_pack();
    let word = |d: crate::state::card::CardDefId| (TokenKind::DefinitionRef as u16, d.0 as i32);
    match source {
        TokenSource::Registered { key, base_pt } => {
            let definition = pack
                .token_id(key)
                .ok_or_else(|| SceneReadError::projection(format!("unknown token {key}")))?;
            let mut text = vec![word(definition)];
            if let Some((power, toughness)) = *base_pt {
                text.extend(program(&Modification::base_pt(
                    Some(power),
                    Some(toughness),
                ))?);
            }
            Ok(text)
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
                    definition_tokens_unchecked(&values.definition, pack)
                        .map_err(|e| SceneReadError::projection(e.to_string()))?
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
        choice: &ValueChoice,
    ) -> Result<(), SceneReadError> {
        let (kind, value) = match choice {
            ValueChoice::Color(color) => (ValueChoiceKind::Color, program(color)?),
            ValueChoice::CreatureType(kind) => (ValueChoiceKind::CreatureType, program(kind)?),
            ValueChoice::CardName(name) => (
                ValueChoiceKind::CardName {
                    filter: NameFilter::Any,
                },
                vec![name_word(name, &default_content_pack().name_candidates())],
            ),
            ValueChoice::Opponent(seat) => {
                let opponent = self.target(Target::Player(*seat));
                self.edge(node, opponent, answer(AnswerLabel::Opponent));
                return Ok(());
            }
            ValueChoice::Parity(parity) => (ValueChoiceKind::Parity, program(parity)?),
            ValueChoice::CardType(t) => (ValueChoiceKind::NoncreatureCardType, program(t)?),
            ValueChoice::BasicLandType(s) => (ValueChoiceKind::BasicLandType, program(s)?),
            ValueChoice::AnchorWord(word) => {
                (ValueChoiceKind::AnchorWord(Vec::new()), program(word)?)
            }
            ValueChoice::Number(number) => {
                let kind = ValueChoiceKind::Number { min: 0, max: 0 };
                let mut terms = program(&kind)?;
                terms.extend(super::number(*number as i32));
                self.nodes[node].programs.push(terms);
                return Ok(());
            }
            // Objects link permanents in standing_edges.
            ValueChoice::Objects(_) => return Ok(()),
        };
        let mut terms = program(&kind)?;
        terms.extend(value);
        self.nodes[node].programs.push(terms);
        Ok(())
    }

    /// The answers of a simultaneous move belong to their own public
    /// entrants, including tokens that have not acquired a zone yet.
    fn answered_entries(&mut self, batch: &EventBatch) -> Result<(), SceneReadError> {
        for pending in &batch.events {
            if let ProposedEvent::ZoneMove {
                object_id,
                from,
                to: ZoneType::Battlefield,
                entry,
            } = &pending.event
            {
                if let Some(choice) = entry.chosen.as_ref().filter(|_| !entry.is_face_down()) {
                    if let Some(node) =
                        self.move_subject(*object_id, *from, ZoneType::Battlefield, entry)
                    {
                        self.entry_answer(node, choice)?;
                        self.context.push((answer(AnswerLabel::Selected), node));
                    }
                }
            }
        }
        Ok(())
    }

    /// Some resolving spells have left the stack list, and a damage source
    /// may already have left play. Only the viewer's reference can name it.
    pub(super) fn replacement_object(&mut self, object: ObjectId) -> Option<usize> {
        if let Some(&node) = self.cards.get(&object) {
            return Some(node);
        }
        let reference = self.game.visible_reference(object, self.viewer);
        reference.definition?;
        let node = self.reference_node(object, reference);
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
        let record = self.game.state.entry_object(object);
        let node = self.node(
            NodeData::Object(self.live_frame(object, record, record.keywords)),
            Some(record.definition_id),
            Vec::new(),
        );
        self.cards.insert(object, node);
        Some(node)
    }

    fn entry_terms(
        &mut self,
        entry: &ZoneEntry,
        terms: &mut Program,
    ) -> Result<(), SceneReadError> {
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
            EntryFace::Front | EntryFace::FaceDown => {}
        }
        for counter in entry.counters.iter() {
            terms.extend(program(&counter)?);
        }
        if let Some(player) = entry.controller {
            let node = self.target(Target::Player(player));
            self.context.push((answer(AnswerLabel::Controller), node));
        }
        if let Some(defender) = entry
            .attack_target
            .and_then(|t| self.game.attack_target_subject(t))
        {
            let node = self.target(defender);
            self.context.push(((EdgeKind::Attacks, None), node));
        }
        if let Some(attacker) = entry.blocked_attacker {
            terms.push(EventWord::EntersBlocking.word());
            if let Ok(attacker) = self.game.lookup_current_permanent(attacker) {
                let node = self.target(Target::Permanent(attacker));
                self.context.push(((EdgeKind::Blocks, None), node));
            }
        }
        if let Some(node) = entry
            .attached_to
            .and_then(|host| self.attachment_node(host))
        {
            self.context.push(((EdgeKind::Attached, None), node));
        }
        Ok(())
    }

    /// The proposed event under the cursor supplies the prompt's public terms
    /// both during a replacement order and while choosing a resolving mode.
    pub(super) fn event_prompt<'frame>(
        &mut self,
        frame: &'frame EffectFrame,
    ) -> Result<&'frame ProposedEvent, SceneReadError> {
        let batch = frame
            .batch
            .as_ref()
            .ok_or_else(|| SceneReadError::projection("missing replacement batch"))?;
        let pending = batch
            .events
            .get(batch.cursor)
            .ok_or_else(|| SceneReadError::projection("missing replacement event"))?;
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
                    self.context.push((answer(AnswerLabel::By), player));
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
                ..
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
                        (DiscardCause::Cost(_), FrameCompletion::CostStep { payment, .. }) => {
                            self.game.payment_source_object(&payment.operation)
                        }
                        (DiscardCause::Cost(_), FrameCompletion::Paid { payment, .. }) => {
                            self.game.payment_source_object(&payment.operation)
                        }
                        (DiscardCause::Cost(_), FrameCompletion::Activated { ability, .. }) => {
                            Some(ability.source_object)
                        }
                        _ => source,
                    };
                    terms.push(EventWord::Discard.word());
                    terms.extend(program(&cause)?);
                    if let Some(seat) = player {
                        let node = self.target(Target::Player(seat));
                        self.context
                            .push((answer(AnswerLabel::DiscardController), node));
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
                added,
                entry,
            } => {
                let mut terms = token_program(definition)?;
                terms.extend(program(count)?);
                for (source, extra) in added.as_deref().into_iter().flatten() {
                    terms.extend(token_program(source)?);
                    terms.extend(program(extra)?);
                }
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
            ProposedEvent::Draw { player, draw_step } => (
                EventWord::Draw,
                program(draw_step)?,
                Some(self.target(Target::Player(*player))),
                frame.source(),
            ),
            ProposedEvent::Mill { player, count } => (
                EventWord::Mill,
                program(count)?,
                Some(self.target(Target::Player(*player))),
                frame.source(),
            ),
            ProposedEvent::Connive { conniver, .. } => (
                EventWord::Connive,
                program(&())?,
                self.replacement_object(*conniver),
                frame.source(),
            ),
            ProposedEvent::Destroy { target, cause, .. } => (
                EventWord::Destroy,
                program(cause)?,
                Some(self.card(*target)?),
                frame.source(),
            ),
            ProposedEvent::Sacrifice { .. } => {
                return Err(SceneReadError::projection("unnormalized replacement event"));
            }
        };
        if let Some(target) = recipient {
            self.ask_on(target);
        }
        self.ask_text.push(event.word());
        self.ask_text.extend(terms);
        if let Some(node) = source.and_then(|object| self.replacement_object(object)) {
            self.context.push(((EdgeKind::Source, None), node));
        }
        Ok(&pending.event)
    }

    pub(super) fn entry_copy(
        &mut self,
        frame: &EffectFrame,
        replacement_index: usize,
        actions: &[Action],
    ) -> Result<(), SceneReadError> {
        let event = self.event_prompt(frame)?;
        let ProposedEvent::ZoneMove { entry, .. } = event else {
            return Err(SceneReadError::projection("entry copy needs a zone move"));
        };
        self.ask_term = Some(AskTerm::EntersAsCopy);
        let replacement = self
            .game
            .entry_copy_replacement(event, replacement_index)
            .ok_or_else(|| SceneReadError::projection("missing entry copy replacement"))?;
        let mut copy = program(replacement)?;
        if let Some(spell) = entry.spell.as_ref().filter(|spell| spell.x > 0) {
            super::append_term(&mut copy, number(spell.x.into()));
        }
        self.offers(actions, |view, action| match action {
            Action::ChooseTarget {
                target: target @ (Target::Permanent(_) | Target::GraveyardCard(_)),
                ..
            } => Ok((copy.clone(), Some(view.target(*target)))),
            Action::Decline { .. } => Ok((vec![TextTerm::Decline.word()], None)),
            _ => Err(unsupported(action)),
        })
    }

    pub(super) fn entry_attack(
        &mut self,
        frame: &EffectFrame,
        actions: &[Action],
    ) -> Result<(), SceneReadError> {
        self.event_prompt(frame)?;
        self.ask_term = Some(AskTerm::Attackers);
        self.offers(actions, |view, action| match action {
            Action::ChooseTarget {
                target: target @ (Target::Player(_) | Target::Permanent(_)),
                ..
            } => Ok((Program::new(), Some(view.target(*target)))),
            _ => Err(unsupported(action)),
        })
    }

    pub(super) fn entry_order(
        &mut self,
        frame: &EffectFrame,
        questions: &[MemberQuestion],
        actions: &[Action],
    ) -> Result<(), SceneReadError> {
        let batch = frame
            .batch
            .as_ref()
            .ok_or_else(|| SceneReadError::projection("missing entry batch"))?;
        self.answered_entries(batch)?;
        self.ask_term = Some(AskTerm::Order);
        if let Some(source) = frame.source().and_then(|id| self.replacement_object(id)) {
            self.context.push(((EdgeKind::Source, None), source));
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
                return Err(SceneReadError::projection("entry order needs a zone move"));
            };
            let entrant = view
                .move_subject(*object_id, *from, *to, entry)
                .unwrap_or_else(|| view.reference_node(*object_id, Default::default()));
            let terms = match &question.decision {
                Decision::ChooseEntryValue { question, .. }
                | Decision::NameCard {
                    after: AfterNaming::Entry { question },
                    ..
                } => program(&question.kind)?,
                _ => vec![],
            };
            Ok((terms, Some(entrant)))
        })
    }

    pub(super) fn entry_value(
        &mut self,
        kind: ValueChoiceKind,
        scope: NameScope,
        actions: &[Action],
    ) -> Result<(), SceneReadError> {
        self.ask_term = Some(AskTerm::Chosen);
        self.ask_text.extend(program(&kind)?);
        self.offers(actions, |view, action| {
            let Action::ChooseMode { mode, player } = action else {
                return Err(unsupported(action));
            };
            let operand = match (&kind, scope.option(*mode)) {
                (ValueChoiceKind::Color, Some(NameOption::Name(row))) => {
                    program(&Color::COLORS[row])?
                }
                (ValueChoiceKind::CreatureType, Some(NameOption::Name(row))) => {
                    program(&creature_type_names()[row])?
                }
                (ValueChoiceKind::CreatureType, Some(NameOption::Group(group))) => {
                    let types = creature_type_names();
                    let bounds = (types[group.start], types[group.end - 1]);
                    literal(Some(TextTerm::Group.word()), program(&bounds)?)
                }
                (ValueChoiceKind::LorwynCreatureType, Some(NameOption::Name(row))) => {
                    program(&crate::state::subtype::LORWYN_CREATURE_TYPES[row])?
                }
                (ValueChoiceKind::Opponent, Some(NameOption::Name(_))) => {
                    let opponent = view.target(Target::Player(view.game.next_player(*player)));
                    return Ok((Program::new(), Some(opponent)));
                }
                (ValueChoiceKind::Number { min, .. }, Some(NameOption::Name(row))) => {
                    number(i32::from(*min) + row as i32)
                }
                (ValueChoiceKind::LifeToPay, Some(NameOption::Name(row))) => number(row as i32),
                (ValueChoiceKind::NoncreatureCardType, Some(NameOption::Name(row))) => {
                    program(&crate::state::card::CardType::NONCREATURE[row])?
                }
                (ValueChoiceKind::BasicLandType, Some(NameOption::Name(row))) => {
                    program(&crate::state::subtype::BASIC_LAND_TYPES[row])?
                }
                // CR 702.136a: row 0 is the +1/+1 counter, row 1 is haste.
                (ValueChoiceKind::Riot, Some(NameOption::Name(0))) => {
                    program(&crate::state::permanent::CounterKind::PlusOnePlusOne)?
                }
                (ValueChoiceKind::Riot, Some(NameOption::Name(1))) => {
                    program(&crate::state::card::Keyword::Haste)?
                }
                (ValueChoiceKind::Parity, Some(NameOption::Name(row))) => {
                    program(&crate::state::permanent::Parity::ALL[row])?
                }
                (ValueChoiceKind::LifeToPay, Some(NameOption::Group(group))) => literal(
                    Some(TextTerm::Group.word()),
                    [number(group.start as i32), number((group.end - 1) as i32)].concat(),
                ),
                (ValueChoiceKind::AnchorWord(words), Some(NameOption::Name(row))) => {
                    program(&words[row])?
                }
                _ => return Err(unsupported(action)),
            };
            Ok((operand, None))
        })
    }

    pub(super) fn name_card(
        &mut self,
        frame: &EffectFrame,
        decision: &Decision,
        actions: &[Action],
    ) -> Result<(), SceneReadError> {
        let Decision::NameCard {
            after,
            names,
            scope,
            ..
        } = decision
        else {
            unreachable!("expected a naming decision");
        };
        self.ask_term = Some(AskTerm::Name);
        match after {
            AfterNaming::Entry { question } => {
                self.event_prompt(frame)?;
                self.ask_text.extend(program(&question.kind)?);
            }
            AfterNaming::Exile { player, count } => {
                let node = self.resolving_choice(frame, decision)?;
                let text = effect_program(&[Effect::NameAndExileFromTargetPlayer {
                    player: player.clone(),
                    count: *count,
                    artifact_only: scope.artifact_only(),
                }])?;
                let span = self.instruction_span(node, text);
                if let Some(target) = self.game.selected_player(player, frame) {
                    let target = self.target(Target::Player(target));
                    self.instruction_edge(node, span, answer(AnswerLabel::Target), target, 0);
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
                    literal(Some(TextTerm::Group.word()), bounds.to_vec())
                }
                Some(NameOption::Name(row)) => {
                    let name = &names.get(row).expect("offered card name").name;
                    vec![name_word(name, &installed)]
                }
                None => return Err(unsupported(action)),
            };
            Ok((operand, None))
        })
    }

    /// One CR 616.1 choice applies to the batch member at the engine's cursor.
    /// Only published actions are offers: a payment can exclude some candidates.
    pub(super) fn replacement_order(
        &mut self,
        frame: &EffectFrame,
        candidates: &[ReplacementCandidate],
        actions: &[Action],
    ) -> Result<(), SceneReadError> {
        self.event_prompt(frame)?;
        self.ask_term = Some(AskTerm::Replacements);
        self.offers(actions, |view, action| {
            let mode = match action {
                Action::ChooseMode { mode, .. } => mode,
                Action::Decline { .. } => {
                    return Ok((literal(Some(TextTerm::Decline.word()), Vec::new()), None))
                }
                _ => return Err(unsupported(action)),
            };
            let candidate = candidates.get(*mode).ok_or_else(|| unsupported(action))?;
            let mut text = program(&candidate.effect)?;
            // A resolved shield is on its recipient. Its creator may have left.
            if let Some(definition) = candidate.source_definition.and_then(|d| d.catalog_id()) {
                super::append_term(
                    &mut text,
                    literal(
                        Some(TextTerm::Source.word()),
                        vec![(TokenKind::DefinitionRef as u16, definition.0 as i32)],
                    ),
                );
            }
            let focus = view.replacement_object(candidate.source());
            Ok((text, focus))
        })
    }
}
