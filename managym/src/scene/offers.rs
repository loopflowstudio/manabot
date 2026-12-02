//! Resolve each published action against the decision that offered it.
use super::{
    inset_word, program, rows::Spell, Ability, ArrowRole, EventWord, Instructions, Offer,
    OfferRole, Operand, Program, Projection, PromptKind, RowData,
};
use crate::{
    agent::action::{Action, ActionSpaceKind, AgentError},
    cards::{content_pack::default_content_pack, tokens::TokenKind},
    flow::{
        combat::AttackTarget,
        decision::{Decision, EffectFrame, ResolutionCastOffer, SpendCompletion},
        game::{CastChoices, PendingChoice},
        payment::Operation,
        proposed_event::{ProposedDamageTarget, ProposedEvent, ReplacementCandidate},
    },
    state::{
        ability::{Effect, Modes},
        card::SpellProfile,
        game_object::{ObjectId, ObjectKind, PlayerId, Target},
        mana::{Color, ManaCost},
    },
};
use serde::Serialize;

fn pips(cost: &ManaCost) -> Result<Program, AgentError> {
    #[derive(Serialize)]
    #[serde(rename = "ManaCost")]
    struct Pips<'a> {
        cost: &'a [u8; 7],
        mana_value: u8,
        #[serde(skip_serializing_if = "<[_]>::is_empty")]
        hybrid: &'a [[Color; 2]],
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        x: u8,
    }
    program(&Pips {
        cost: &cost.cost,
        mana_value: cost.mana_value,
        hybrid: &cost.hybrid,
        x: cost.x,
    })
}

impl Projection<'_> {
    fn announced_ability(
        &mut self,
        player: PlayerId,
        definition: Option<crate::state::card::CardDefId>,
        program: Program,
    ) -> usize {
        self.row(
            RowData::Ability(Ability {
                viewer_controls: (player == self.viewer).into(),
                stack_depth: 0,
            }),
            definition,
            program,
        )
    }

    fn announce(
        &mut self,
        object: ObjectId,
        player: PlayerId,
        cast: CastChoices,
        chosen: &[usize],
    ) -> Result<usize, AgentError> {
        let card = &self.game.state[object];
        let (definition, face) = default_content_pack()
            .spell_printing(card, cast.profile)
            .ok_or_else(|| AgentError("missing announced Scene face".into()))?;
        let row = self.spell_row(
            Spell {
                viewer_controls: (self.viewer == player).into(),
                stack_depth: 0,
                is_copy: (!card.is_card()).into(),
                from_prepared: cast.from_prepared.into(),
                x: cast.x.into(),
            },
            definition,
            cast.profile,
            &face.spell_effects_for_modes(chosen),
        )?;
        self.scene.about = Some(row);
        Ok(row)
    }

    fn play_offer(
        &self,
        object: ObjectId,
        profile: SpellProfile,
        role: OfferRole,
    ) -> Result<(Vec<Operand>, Vec<usize>), AgentError> {
        let (definition, face) = default_content_pack()
            .spell_printing(&self.game.state[object], profile)
            .ok_or_else(|| AgentError("missing offered Scene face".into()))?;
        let mut operands = vec![role.text(program(&face.spell_effects)?)];
        // The focus stays on the physical card, even when the offered back
        // face has its own catalog embedding and no spell instructions.
        let face_word = if profile == SpellProfile::BackFace {
            Some((TokenKind::DefinitionRef as u16, definition.0 as i32))
        } else {
            inset_word(profile)
        };
        if let Some(word) = face_word {
            operands.push(OfferRole::Face.text(vec![word]));
        }
        Ok((operands, vec![self.card(object)?]))
    }

    fn payment_subject(
        &mut self,
        player: PlayerId,
        operation: &Operation,
    ) -> Result<(), AgentError> {
        match operation {
            Operation::Spell(s) => {
                let face = s.cast.spell(&self.game.state[s.object]);
                let source = self.announce(s.object, player, s.cast, &s.chosen_modes)?;
                self.bind(
                    source,
                    &Instructions::spell(face, &s.chosen_modes),
                    &s.targets,
                    &s.target_req_indices,
                )?;
            }
            Operation::Activation {
                ability,
                targets,
                target_req_indices,
                ..
            } => {
                let row = self.announced_ability(player, None, program(&ability.effects)?);
                self.scene.about = Some(row);
                self.bind(
                    row,
                    &Instructions::whole(&ability.effects),
                    targets,
                    target_req_indices,
                )?;
            }
        }
        Ok(())
    }

    fn permanent_ability_offer(
        &mut self,
        a: &Action,
    ) -> Result<(Vec<Operand>, Vec<usize>), AgentError> {
        let (role, body, focus) = match a {
            Action::TapForMana { permanent, .. } => (
                OfferRole::Tap,
                vec![],
                vec![self.target(Target::Permanent(*permanent))],
            ),
            Action::ActivateAbility {
                permanent,
                ability_index,
                ..
            } => {
                let chars = self.game.characteristics(*permanent);
                (
                    OfferRole::Activate,
                    program(&chars.activated_abilities[*ability_index])?,
                    vec![self.target(Target::Permanent(*permanent))],
                )
            }
            _ => return Err(unsupported(a)),
        };
        Ok((vec![role.text(body)], focus))
    }

    fn offers(
        &mut self,
        actions: &[Action],
        mut read: impl FnMut(&mut Self, &Action) -> Result<(Vec<Operand>, Vec<usize>), AgentError>,
    ) -> Result<(), AgentError> {
        for (action, native) in actions.iter().enumerate() {
            let (operands, focus) = read(self, native)?;
            self.scene.offers.push(Offer {
                action,
                operands,
                focus,
            });
        }
        Ok(())
    }

    fn modes(&mut self, actions: &[Action], modes: &Modes) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::Modes.word();
        self.offers(actions, |_, action| {
            Ok((
                vec![match action {
                    Action::ChooseMode { mode, .. } => {
                        OfferRole::Bullet.text(program(&modes.modes[*mode])?)
                    }
                    Action::Decline { .. } => OfferRole::Finish.bare(),
                    _ => return Err(unsupported(action)),
                }],
                vec![],
            ))
        })
    }

    fn choose_target(
        &mut self,
        actions: &[Action],
        text: &Instructions<'_>,
        requirement: usize,
    ) -> Result<(), AgentError> {
        let (instruction, operand) = text.binding(requirement)?;
        self.prompt_operand = operand;
        self.scene.prompt_kind = PromptKind::Target.word();
        self.prompt_program = instruction;
        self.offers(actions, |view, action| match action {
            Action::ChooseTarget { target, .. } => {
                Ok((vec![OfferRole::Target.bare()], vec![view.target(*target)]))
            }
            Action::Decline { .. } => Ok((vec![OfferRole::Finish.bare()], vec![])),
            _ => Err(unsupported(action)),
        })
    }

    /// One CR 616.1 choice applies to the batch member at the engine's cursor.
    /// Only published actions are offers: a payment can exclude some candidates.
    fn replacement_order(
        &mut self,
        frame: &EffectFrame,
        candidates: &[ReplacementCandidate],
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let batch = frame
            .batch
            .as_ref()
            .ok_or_else(|| AgentError("missing Scene replacement batch".into()))?;
        let pending = batch
            .events
            .get(batch.cursor)
            .ok_or_else(|| AgentError("missing Scene replacement event".into()))?;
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
                    recipient,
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
                    self.prompt_arrows.push((ArrowRole::PlacedBy, player));
                }
                (
                    EventWord::CounterChange,
                    program(&(kind, delta, provenance.cause, provenance.replaced))?,
                    self.card(*target)?,
                    frame.source(),
                )
            }
            _ => return Err(AgentError("unsupported Scene replacement event".into())),
        };
        self.scene.prompt_kind = PromptKind::OrderReplacement.word();
        self.scene.about = Some(recipient);
        self.prompt_program.push(event.word());
        self.prompt_program.extend(terms);
        if let Some(object) = source {
            let row = self.cards.get(&object).copied().or_else(|| {
                // A departed source can still have a visible last-known printing.
                let definition = self
                    .game
                    .visible_reference(object, self.viewer)
                    .definition?;
                Some(self.reference_row(Some(definition)))
            });
            if let Some(row) = row {
                self.prompt_arrows.push((ArrowRole::Source, row));
            }
        }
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
            Ok((operands, vec![view.card(candidate.source())?]))
        })
    }

    pub(super) fn decision(
        &mut self,
        kind: ActionSpaceKind,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let game = self.game;
        if let Some(suspended) = game.state.suspended_decision.as_ref() {
            match &suspended.decision {
                Decision::OrderReplacement { candidates, .. } => {
                    return self.replacement_order(&suspended.frame, candidates, actions);
                }
                Decision::ManaSpend {
                    player,
                    cost,
                    completion,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::Spend.word();
                    self.prompt_program = pips(cost)?;
                    if let SpendCompletion::Announced(payment) = completion.as_ref() {
                        self.payment_subject(*player, &payment.operation)?;
                    }
                    let choices = game.mana_spend_choices(*player, cost);
                    return self.offers(actions, |_, a| {
                        let Action::ChooseMode {
                            mode,
                            player: payer,
                        } = a
                        else {
                            return Err(unsupported(a));
                        };
                        let choice = choices
                            .get(*mode)
                            .filter(|_| payer == player)
                            .ok_or_else(|| unsupported(a))?;
                        Ok((
                            vec![
                                OfferRole::Unit.text(program(&choice.unit)?),
                                OfferRole::Remaining.text(pips(&choice.remaining)?),
                            ],
                            vec![],
                        ))
                    });
                }
                Decision::CastDuringResolution {
                    offer: ResolutionCastOffer::Cascade { object, below, .. },
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::CastDuringResolution.word();
                    self.scene.about = Some(self.card(*object)?);
                    self.prompt_program = program(&(Effect::Cascade, below))?;
                    return self.offers(actions, |view, action| match action {
                        Action::SelectCard { object, .. } | Action::CastSpell { object, .. } => {
                            view.play_offer(*object, action.spell_profile(), OfferRole::CastFree)
                        }
                        Action::Decline { .. } => Ok((vec![OfferRole::Decline.bare()], vec![])),
                        _ => Err(unsupported(action)),
                    });
                }
                Decision::PartitionPiles {
                    looked,
                    face_up,
                    next,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::Partition.word();
                    self.scene.about = Some(self.card(looked[*next])?);
                    return self.offers(actions, |view, a| {
                        let Action::ChooseMode { mode, .. } = a else {
                            return Err(unsupported(a));
                        };
                        let up = *mode == 0;
                        let side = if up {
                            OfferRole::FaceUp
                        } else {
                            OfferRole::FaceDown
                        };
                        let focus = looked[..*next]
                            .iter()
                            .filter(|id| face_up.contains(id) == up)
                            .map(|id| view.card(*id))
                            .collect::<Result<_, _>>()?;
                        Ok((vec![side.bare()], focus))
                    });
                }
                Decision::ChoosePile {
                    looked,
                    face_up,
                    owner,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::ChoosePile.word();
                    let entitled = game.shares_information(self.viewer, *owner);
                    return self.offers(actions, |view, a| {
                        let Action::ChooseMode { mode, .. } = a else {
                            return Err(unsupported(a));
                        };
                        let (side, count) = if *mode == 0 {
                            (OfferRole::FaceUp, face_up.len())
                        } else {
                            (OfferRole::FaceDown, looked.len() - face_up.len())
                        };
                        let focus = if *mode == 0 {
                            face_up
                                .iter()
                                .map(|id| view.card(*id))
                                .collect::<Result<_, _>>()?
                        } else if entitled {
                            looked
                                .iter()
                                .filter(|id| !face_up.contains(id))
                                .map(|id| view.card(*id))
                                .collect::<Result<_, _>>()?
                        } else {
                            vec![]
                        };
                        Ok((vec![side.text(program(&count)?)], focus))
                    });
                }
                _ => return Err(AgentError("unsupported suspended Scene decision".into())),
            }
        }
        let placing = game
            .state
            .trigger_placement
            .as_ref()
            .and_then(|p| p.placing.as_ref());
        match (game.pending_choice.as_ref(), placing) {
            (
                Some(PendingChoice::AnnounceX {
                    player,
                    object,
                    cast,
                }),
                _,
            ) => {
                self.scene.prompt_kind = PromptKind::AnnounceX.word();
                self.announce(*object, *player, *cast, &[])?;
                self.offers(actions, |_, action| match action {
                    Action::ChooseMode { mode, .. } => {
                        Ok((vec![OfferRole::X.text(program(mode)?)], vec![]))
                    }
                    _ => Err(unsupported(action)),
                })
            }
            (Some(PendingChoice::Pay { player, payment }), _) if payment.paying_mana() => {
                self.scene.prompt_kind = PromptKind::PayMana.word();
                self.prompt_program = pips(payment.mana().0)?;
                self.payment_subject(*player, &payment.operation)?;
                self.offers(actions, |view, a| match a {
                    Action::PayCost { .. } => Ok((vec![OfferRole::Pay.bare()], vec![])),
                    _ => view.permanent_ability_offer(a),
                })
            }
            (
                Some(PendingChoice::SpellMode {
                    player,
                    object,
                    cast,
                    chosen_modes,
                }),
                _,
            ) => {
                let face = cast.spell(&game.state[*object]);
                self.announce(*object, *player, *cast, chosen_modes)?;
                self.modes(actions, face.spell_modes().expect("announced modes"))
            }
            (Some(PendingChoice::ChooseTargets { targeting: t, .. }), _) => {
                let face = t.cast.spell(&game.state[t.object]);
                let source = self.announce(t.object, t.player, t.cast, &t.chosen_modes)?;
                let text = Instructions::spell(face, &t.chosen_modes);
                self.bind(source, &text, &t.chosen, &t.chosen_req_indices)?;
                self.choose_target(actions, &text, t.requirement_index)
            }
            (None, Some(t)) => {
                let rule = game
                    .pending_trigger_rule(t)
                    .ok_or_else(|| AgentError("missing Scene trigger rule".into()))?;
                let source = self.announced_ability(
                    t.controller,
                    Some(game.pending_trigger_definition(t)),
                    program(&rule.shown(t.final_modes()))?,
                );
                self.scene.about = Some(source);
                if kind == ActionSpaceKind::Modal {
                    return self.modes(
                        actions,
                        rule.modes()
                            .ok_or_else(|| AgentError("missing Scene trigger modes".into()))?,
                    );
                }
                let text = Instructions::new(rule.effects, &t.chosen_modes);
                self.bind(source, &text, &t.targets, &t.target_req_indices)?;
                self.choose_target(actions, &text, t.requirement_index)
            }
            (None, None)
                if matches!(
                    kind,
                    ActionSpaceKind::DeclareAttacker | ActionSpaceKind::DeclareBlocker
                ) =>
            {
                let Some((_, _, creature)) = game.action_space().and_then(|space| space.declarer())
                else {
                    return Err(AgentError("Scene combat prompt has no declarer".into()));
                };
                self.scene.about = Some(self.target(Target::Permanent(creature)));
                self.scene.prompt_kind = if kind == ActionSpaceKind::DeclareAttacker {
                    PromptKind::DeclareAttacker
                } else {
                    PromptKind::DeclareBlocker
                }
                .word();
                self.offers(actions, |view, a| {
                    let (role, target) = match a {
                        Action::DeclareAttacker {
                            attack: Some(AttackTarget::Player(seat)),
                            ..
                        } => (OfferRole::Attack, Some(view.target(Target::Player(*seat)))),
                        Action::DeclareAttacker {
                            attack: Some(AttackTarget::Permanent(object)),
                            ..
                        } => (OfferRole::Attack, Some(view.card(*object)?)),
                        Action::DeclareBlocker {
                            attacker: Some(id), ..
                        } => (OfferRole::Block, Some(view.target(Target::Permanent(*id)))),
                        Action::DeclareAttacker { attack: None, .. }
                        | Action::DeclareBlocker { attacker: None, .. } => {
                            (OfferRole::Decline, None)
                        }
                        _ => return Err(unsupported(a)),
                    };
                    Ok((vec![role.bare()], target.into_iter().collect()))
                })
            }
            (None, None) if kind == ActionSpaceKind::Priority => {
                self.scene.prompt_kind = PromptKind::Priority.word();
                self.scene.about = game
                    .state
                    .stack_objects
                    .last()
                    .map(|item| self.targets[&item.as_target()]);
                self.offers(actions, |view, a| match a {
                    Action::PassPriority { .. } => Ok((vec![OfferRole::Pass.bare()], vec![])),
                    Action::CastSpell {
                        object,
                        profile,
                        route,
                        player,
                    }
                    | Action::PlayLand {
                        object,
                        profile,
                        route,
                        player,
                    } => {
                        let card = &game.state[*object];
                        let role = match a {
                            Action::CastSpell { .. }
                                if card.kind() == ObjectKind::SpellCopy
                                    && game
                                        .selected_priority_cast(*player, *object, *profile, *route)?
                                        .from_prepared =>
                            {
                                OfferRole::CastPrepared
                            }
                            Action::CastSpell { route: None, .. } => OfferRole::Cast,
                            Action::PlayLand { route: None, .. } => OfferRole::Land,
                            _ => return Err(unsupported(a)),
                        };
                        view.play_offer(*object, *profile, role)
                    }
                    _ => view.permanent_ability_offer(a),
                })
            }
            _ => Err(AgentError("unsupported Scene decision".into())),
        }
    }
}

fn unsupported(action: &Action) -> AgentError {
    AgentError(format!(
        "unsupported Scene offer {:?}",
        action.action_type()
    ))
}
