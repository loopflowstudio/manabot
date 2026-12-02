//! Resolve each published action against the decision that offered it.
use super::{program, Instructions, Offer, Operand, Program, Projection, Role};
use crate::{
    agent::action::{Action, ActionSpaceKind, AgentError},
    flow::{
        decision::{Decision, SpendCompletion},
        game::PendingChoice,
        payment::Operation,
    },
    state::{
        ability::Modes,
        card::PrintedCharacteristics,
        game_object::{ObjectId, PlayerId, Target},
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
    fn announce(
        &mut self,
        object: ObjectId,
        player: PlayerId,
        face: &PrintedCharacteristics,
        chosen: &[usize],
    ) -> Result<usize, AgentError> {
        let row = self.pending(
            Role::Spell,
            program(&face.spell_effects_for_modes(chosen))?,
            self.game.state[object].definition_id.catalog_id(),
            player,
        );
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
        self.scene.prompt = Role::Modes.bare();
        self.offers(actions, |_, action| {
            Ok((
                vec![match action {
                    Action::ChooseMode { mode, .. } => {
                        Role::Bullet.text(program(&modes.modes[*mode])?)
                    }
                    Action::Decline { .. } => Role::Finish.bare(),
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
        self.scene.prompt_operand = operand;
        self.scene.prompt = Role::Target.text(instruction);
        self.offers(actions, |view, action| match action {
            Action::ChooseTarget { target, .. } => {
                Ok((vec![Role::Target.bare()], vec![view.target(*target)]))
            }
            Action::Decline { .. } => Ok((vec![Role::Finish.bare()], vec![])),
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
                    self.scene.prompt = Role::Spend.text(pips(cost)?);
                    self.scene.rows[self.targets[&Target::Player(*player)]].values[8] = 1;
                    if let SpendCompletion::Announced(payment) = completion.as_ref() {
                        match &payment.operation {
                            Operation::Spell(s) => {
                                let face = s.cast.spell(&game.state[s.object]);
                                let source =
                                    self.announce(s.object, *player, face, &s.chosen_modes)?;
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
                                let row = self.pending(
                                    Role::Ability,
                                    program(&ability.effects)?,
                                    None,
                                    *player,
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
                                Role::Unit.text(program(&choice.unit)?),
                                Role::Remaining.text(pips(&choice.remaining)?),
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
                    self.scene.prompt = Role::Partition.bare();
                    self.scene.about = Some(self.card(looked[*next]));
                    let remaining = &looked[*next + 1..];
                    for id in remaining {
                        self.card(*id);
                    }
                    return self.offers(actions, |view, a| {
                        let Action::ChooseMode { mode, .. } = a else {
                            return Err(unsupported(a));
                        };
                        let up = *mode == 0;
                        let side = if up { Role::FaceUp } else { Role::FaceDown };
                        let focus = looked[..*next]
                            .iter()
                            .filter(|id| face_up.contains(id) == up)
                            .map(|id| view.card(*id))
                            .collect();
                        Ok((vec![side.bare()], focus))
                    });
                }
                Decision::ChoosePile {
                    looked,
                    face_up,
                    owner,
                    ..
                } => {
                    self.scene.prompt = Role::ChoosePile.bare();
                    let entitled = game.shares_information(self.viewer, *owner);
                    return self.offers(actions, |view, a| {
                        let Action::ChooseMode { mode, .. } = a else {
                            return Err(unsupported(a));
                        };
                        let (side, count) = if *mode == 0 {
                            (Role::FaceUp, face_up.len())
                        } else {
                            (Role::FaceDown, looked.len() - face_up.len())
                        };
                        let focus = if *mode == 0 {
                            face_up.iter().map(|id| view.card(*id)).collect()
                        } else if entitled {
                            looked
                                .iter()
                                .filter(|id| !face_up.contains(id))
                                .map(|id| view.card(*id))
                                .collect()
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
                self.announce(*object, *player, face, chosen_modes)?;
                self.modes(actions, face.spell_modes().expect("announced modes"))
            }
            (Some(PendingChoice::ChooseTargets { targeting: t, .. }), _) => {
                let face = t.cast.spell(&game.state[t.object]);
                let source = self.announce(t.object, t.player, face, &t.chosen_modes)?;
                let text = Instructions::spell(face, &t.chosen_modes);
                self.bind(source, &text, &t.chosen, &t.chosen_req_indices)?;
                self.choose_target(actions, &text, t.requirement_index)
            }
            (None, Some(t)) => {
                let rule = game
                    .pending_trigger_rule(t)
                    .ok_or_else(|| AgentError("missing Scene trigger rule".into()))?;
                let source = self.pending(
                    Role::Ability,
                    program(&rule.shown(t.final_modes()))?,
                    Some(game.pending_trigger_definition(t)),
                    t.controller,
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
            (None, None) if kind == ActionSpaceKind::Priority => {
                self.scene.prompt = Role::Priority.bare();
                self.scene.about = game
                    .state
                    .stack_objects
                    .last()
                    .map(|item| self.targets[&item.as_target()]);
                self.offers(actions, |view, a| {
                    let (role, body, focus) = match a {
                        Action::PassPriority { .. } => (Role::Pass, vec![], vec![]),
                        Action::CastSpell {
                            object,
                            profile,
                            route: None,
                            ..
                        }
                        | Action::PlayLand {
                            object,
                            profile,
                            route: None,
                            ..
                        } => {
                            let face = crate::cards::content_pack::spell_face(
                                &game.state[*object],
                                *profile,
                            )
                            .ok_or_else(|| unsupported(a))?;
                            let role = if matches!(a, Action::CastSpell { .. }) {
                                Role::Cast
                            } else {
                                Role::Land
                            };
                            (
                                role,
                                program(&face.spell_effects)?,
                                vec![view.card(*object)],
                            )
                        }
                        Action::TapForMana { permanent, .. } => (
                            Role::Tap,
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
                                Role::Activate,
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
