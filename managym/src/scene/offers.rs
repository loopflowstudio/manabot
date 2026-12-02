//! Resolve each published action against the decision that offered it.
use super::{
    program, Ability, Instructions, Offer, OfferRole, Operand, Program, Projection, PromptKind,
    RowData,
};
use crate::{
    agent::action::{Action, ActionSpaceKind, AgentError},
    flow::{
        combat::AttackTarget,
        decision::{Decision, SpendCompletion},
        game::{CastChoices, PendingChoice},
        payment::Operation,
    },
    state::{
        ability::Modes,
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
        let face = cast.spell(&self.game.state[object]);
        let row = self.spell_row(
            object,
            player,
            0,
            cast.from_prepared,
            &face.spell_effects_for_modes(chosen),
        )?;
        self.scene.about = Some(row);
        Ok(row)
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

    pub(super) fn decision(
        &mut self,
        kind: ActionSpaceKind,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let game = self.game;
        if let Some(suspended) = game.state.suspended_decision.as_ref() {
            match &suspended.decision {
                Decision::ManaSpend {
                    player,
                    cost,
                    completion,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::Spend.word();
                    self.prompt_program = pips(cost)?;
                    if let SpendCompletion::Announced(payment) = completion.as_ref() {
                        match &payment.operation {
                            Operation::Spell(s) => {
                                let face = s.cast.spell(&game.state[s.object]);
                                let source =
                                    self.announce(s.object, *player, s.cast, &s.chosen_modes)?;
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
                                let row = self.announced_ability(
                                    *player,
                                    None,
                                    program(&ability.effects)?,
                                );
                                self.scene.about = Some(row);
                                self.bind(
                                    row,
                                    &Instructions::whole(&ability.effects),
                                    targets,
                                    target_req_indices,
                                )?;
                            }
                        }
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
                self.offers(actions, |view, a| {
                    let (role, body, focus) = match a {
                        Action::PassPriority { .. } => (OfferRole::Pass, vec![], vec![]),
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
                                            .selected_priority_cast(
                                                *player, *object, *profile, *route,
                                            )?
                                            .from_prepared =>
                                {
                                    OfferRole::CastPrepared
                                }
                                Action::CastSpell { route: None, .. } => OfferRole::Cast,
                                Action::PlayLand { route: None, .. } => OfferRole::Land,
                                _ => return Err(unsupported(a)),
                            };
                            let face = crate::cards::content_pack::spell_face(card, *profile)
                                .ok_or_else(|| unsupported(a))?;
                            (
                                role,
                                program(&face.spell_effects)?,
                                vec![view.card(*object)?],
                            )
                        }
                        Action::TapForMana { permanent, .. } => (
                            OfferRole::Tap,
                            vec![],
                            vec![view.target(Target::Permanent(*permanent))],
                        ),
                        Action::ActivateAbility {
                            permanent,
                            ability_index,
                            ..
                        } => {
                            let chars = game.characteristics(*permanent);
                            (
                                OfferRole::Activate,
                                program(&chars.activated_abilities[*ability_index])?,
                                vec![view.target(Target::Permanent(*permanent))],
                            )
                        }
                        _ => return Err(unsupported(a)),
                    };
                    Ok((vec![role.text(body)], focus))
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
