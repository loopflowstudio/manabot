//! Resolve each published action against the decision that offered it.
use super::{
    inset_word,
    instructions::effect_program,
    nodes::{EventWord, Spell},
    number, program,
    replacements::{exile_instead_of_graveyard, name_word},
    Ability, Card, EdgeRole, Instructions, NodeData, Offer, OfferRole, Operand, Program,
    Projection, PromptKind, TargetAmounts,
};
use crate::{
    agent::action::{Action, ActionSpaceKind, AgentError},
    cards::{
        content_pack::default_content_pack,
        tokens::{public_activation, ProgramKind, TokenKind},
    },
    flow::{
        cast_permission::{PlayGrant, PlayRoute, FORETELL_ACTION_COST},
        combat::AttackTarget,
        decision::{
            pile_members, CastOffer, Decision, Leftover, ManaProduction, ManaUpfrontActivation,
            OfferedCards, SpendCompletion, SuspendedResolution,
        },
        game::{
            ActivatedTargeting, ActivationSource, CastChoices, DivisionParent, PendingChoice,
            SpellTargeting,
        },
        opening::{OpeningChoice, Stage as OpeningStage},
        payment::{AnnouncedSpell, CostComponent, Operation, Payment, PaymentProgress, TapPayment},
        retarget::Retargeted,
        trigger::{PendingTrigger, TriggerPlacement},
    },
    state::{
        ability::{Effect, LibraryEnd, ObjectSelector, PaymentCost, TriggerRule},
        card::{ActivatedAbilityDefinition, SpellProfile},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::{Color, ManaCost},
        payment::{How, Toward},
        predicate::CardPredicate,
        zone::ZoneType,
    },
};
use serde::Serialize;
use std::collections::HashMap;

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

fn activation_program(
    ability: &ActivatedAbilityDefinition,
    effective_cost: Option<ManaCost>,
) -> Result<Program, AgentError> {
    let mut public = public_activation(ability);
    if let Some(mut cost) = effective_cost {
        cost.purpose = public.mana_cost.purpose;
        public.mana_cost = cost;
    }
    // Match the complete catalog span so printed and live text intern together.
    let mut body = program(&public)?;
    body.insert(
        0,
        (TokenKind::ProgramKind as u16, ProgramKind::Activated as i32),
    );
    Ok(body)
}

fn tap_payment(cost: &ManaCost, paid: TapPayment) -> Result<Operand, AgentError> {
    // Keep each pip and its resulting cost together if the tap has alternatives.
    let mut text = program(&(paid.toward, paid.color))?;
    text.extend(pips(&cost.less_pip(paid.color))?);
    Ok(OfferRole::PayWithTap.text(text))
}

fn resolution_costs(payment: &PaymentProgress) -> Result<Program, AgentError> {
    // Use the printed payment vocabulary for the parts still owed. Only
    // these three components can occur during resolution.
    let costs = payment
        .owed
        .iter()
        .map(|component| match component {
            CostComponent::Mana { cost, help } if help.waterbend > 0 => {
                Ok(PaymentCost::waterbend(cost.generic()))
            }
            CostComponent::Mana { cost, .. } => Ok(PaymentCost::Mana(cost.clone())),
            CostComponent::Discard => Ok(PaymentCost::Discard),
            CostComponent::Life(life) => Ok(PaymentCost::Life(*life)),
            _ => Err(AgentError("unknown resolving Scene cost".into())),
        })
        .collect::<Result<Vec<_>, _>>()?;
    program(&costs)
}

impl<'game> Projection<'game> {
    fn announced_ability(
        &mut self,
        player: PlayerId,
        definition: Option<crate::state::card::CardDefId>,
        program: Program,
        x: i32,
    ) -> usize {
        self.node(
            NodeData::Ability(Ability {
                viewer_controls: (player == self.viewer).into(),
                stack_depth: 0,
                x,
            }),
            definition,
            program,
        )
    }

    fn announce_activation(
        &mut self,
        player: PlayerId,
        source: ActivationSource,
        text: Program,
        x: i32,
    ) -> usize {
        let object = self.game.activation_object(source);
        let definition =
            object.and_then(|id| self.game.object_reference(id, self.viewer).definition);
        let node = self.announced_ability(
            player,
            definition.map(crate::state::card::CardDefId),
            text,
            x,
        );
        if let Some(object) = object {
            self.object_edge(node, object, EdgeRole::Source);
        }
        self.prompt_edges.push((EdgeRole::About, node));
        node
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
        let node = self.spell_node(
            Spell {
                viewer_controls: (self.viewer == player).into(),
                stack_depth: 0,
                is_copy: (!card.is_card()).into(),
                from_prepared: cast.from_prepared.into(),
                kicked: cast.kicked.into(),
                x: cast.x.into(),
            },
            definition,
            cast.profile,
            &face.spell_effects_for_modes(chosen),
            cast.exile_instead_of_graveyard,
        )?;
        self.prompt_edges.push((EdgeRole::About, node));
        Ok(node)
    }

    fn announced_spell(
        &mut self,
        player: PlayerId,
        spell: &AnnouncedSpell,
    ) -> Result<(usize, Instructions<'game>), AgentError> {
        let face = spell.cast.spell(&self.game.state[spell.object]);
        let node = self.announce(spell.object, player, spell.cast, &spell.chosen_modes)?;
        let text = Instructions::spell(face, &spell.chosen_modes);
        self.bind(
            node,
            &text,
            &spell.targets,
            &spell.target_req_indices,
            TargetAmounts {
                shares: &spell.target_shares,
                divisions: &spell.target_divisions,
            },
        )?;
        Ok((node, text))
    }

    fn spell_targeting(
        &mut self,
        targeting: &SpellTargeting,
    ) -> Result<Instructions<'game>, AgentError> {
        let t = targeting;
        let face = t.cast.spell(&self.game.state[t.object]);
        let node = self.announce(t.object, t.player, t.cast, &t.chosen_modes)?;
        let text = Instructions::spell(face, &t.chosen_modes);
        self.bind(
            node,
            &text,
            &t.chosen,
            &t.chosen_req_indices,
            TargetAmounts::divisions(&t.target_divisions),
        )?;
        Ok(text)
    }

    fn activation_targeting(
        &mut self,
        targeting: &'game ActivatedTargeting,
    ) -> Result<Instructions<'game>, AgentError> {
        let t = targeting;
        let effects = &t.ability.effects;
        let node = self.announce_activation(t.player, t.source, program(effects)?, t.x);
        let text = Instructions::whole(effects);
        self.bind(
            node,
            &text,
            &t.chosen,
            &t.target_req_indices,
            TargetAmounts::divisions(&t.target_divisions),
        )?;
        Ok(text)
    }

    fn play_offer(
        &self,
        object: ObjectId,
        profile: SpellProfile,
        role: OfferRole,
        permission: Option<(&PlayGrant, PlayerId)>,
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
        let mut focus = vec![self.card(object)?];
        if let Some((grant, caster)) = permission {
            let cost = self.game.grant_cast_cost(grant, face);
            operands
                .push(OfferRole::Permission.text(self.permission_program(grant, caster, cost)?));
            if let Some(&source) = grant.source.and_then(|id| self.cards.get(&id)) {
                focus.push(source);
            }
        }
        Ok((operands, focus))
    }

    fn cast_during_resolution(
        &mut self,
        suspended: &SuspendedResolution,
        offer: &CastOffer,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::CastDuringResolution.word();
        let node = self.resolving_choice(&suspended.frame, &suspended.decision)?;
        let zone = match &offer.cards {
            OfferedCards::Zone(zone) => *zone,
            OfferedCards::Exiled(objects) => {
                for object in objects {
                    if let Some(&card) = self.cards.get(object) {
                        self.prompt_edges.push((EdgeRole::SelectsFrom, card));
                    }
                }
                ZoneType::Exile
            }
            OfferedCards::LibraryTop(object) => {
                self.inspected_cards(node, std::slice::from_ref(object))?;
                ZoneType::Library
            }
            OfferedCards::ExiledWith(source) => {
                if let Some(&creator) = self.cards.get(&source.creator) {
                    self.prompt_edges.push((EdgeRole::SelectsFrom, creator));
                }
                ZoneType::Exile
            }
        };
        self.prompt_program = program(&(
            zone,
            &offer.predicate,
            offer.below,
            offer.budget,
            offer.remaining,
            offer.free,
        ))?;
        let mut decline = match &offer.leftover {
            Leftover::Stay => Vec::new(),
            Leftover::Hand => program(&ZoneType::Hand)?,
            Leftover::Bottom(objects) => {
                for object in objects {
                    if let Some(&card) = self.cards.get(object) {
                        self.prompt_edges.push((EdgeRole::Selected, card));
                    }
                }
                program(&(LibraryEnd::Bottom, true))?
            }
        };
        if !offer.if_none_cast.is_empty() {
            decline.extend(effect_program(&offer.if_none_cast)?);
        }
        let decline = OfferRole::Decline.text(decline);
        let decline_focus = match (&offer.leftover, &offer.cards) {
            (Leftover::Hand, OfferedCards::Exiled(objects)) => objects
                .iter()
                .filter_map(|object| self.cards.get(object).copied())
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        let game = self.game;
        let authority = suspended
            .decision
            .cast_authority()
            .expect("resolution cast");
        self.offers(actions, |view, action| match action {
            Action::SelectCard { object, .. } | Action::CastSpell { object, .. } => {
                let player = action.player();
                let profile = action.spell_profile();
                let cast = game
                    .cast_choices(player, *object, profile, authority)
                    .ok_or_else(|| unsupported(action))?;
                let role = if cast.free {
                    OfferRole::CastFree
                } else {
                    OfferRole::Cast
                };
                let (mut operands, focus) = view.play_offer(*object, profile, role, None)?;
                let face = cast.spell(&game.state[*object]);
                // Only quote mana that is fixed before announcement. The
                // payment prompt prices the choices made in the meantime.
                let fixed = (!cast.free
                    && !game.cast_needs_x_announcement(*object, cast)
                    && face.cost_reduction_if_targets().is_none()
                    && game.spell_cost_branches(*object, cast).len() <= 1
                    && game.hybrid_options(*object, cast).is_none())
                .then(|| game.fixed_cast_cost_choices(player, *object, cast))
                .flatten();
                if let Some(cost) =
                    fixed.and_then(|cast| game.effective_spell_cost(player, *object, cast, None))
                {
                    operands.push(OfferRole::Pay.text(pips(&cost)?));
                }
                if cast.exile_instead_of_graveyard {
                    operands.push(OfferRole::Permission.text(exile_instead_of_graveyard()?));
                }
                Ok((operands, focus))
            }
            Action::Decline { .. } => Ok((vec![decline.clone()], decline_focus.clone())),
            _ => Err(unsupported(action)),
        })
    }

    fn payment_subject(
        &mut self,
        player: PlayerId,
        payment: &Payment,
    ) -> Result<usize, AgentError> {
        let node = match &payment.operation {
            Operation::Spell(spell) => self.announced_spell(player, spell)?.0,
            Operation::Activation {
                ability,
                source,
                x,
                targets,
                target_req_indices,
                target_divisions,
                ..
            } => {
                let node =
                    self.announce_activation(player, *source, program(&ability.effects)?, *x);
                self.bind(
                    node,
                    &Instructions::whole(&ability.effects),
                    targets,
                    target_req_indices,
                    TargetAmounts::divisions(target_divisions),
                )?;
                node
            }
        };
        self.cost_objects(node, &payment.receipt);
        for object in payment.receipt.paid_as(How::Sacrificed) {
            self.object_edge(node, object, EdgeRole::ReservedSacrifice);
        }
        Ok(node)
    }

    fn tap_cost(
        &mut self,
        actions: &[Action],
        predicate: &CardPredicate,
        remaining: usize,
        toward: Toward,
    ) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::TapCost.word();
        self.prompt_program = program(&(predicate, remaining, toward))?;
        self.select_cards(actions, OfferRole::Tap.bare(), None)
    }

    fn announced_mana_payment(
        &mut self,
        player: PlayerId,
        payment: &Payment,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let (cost, _) = payment.mana();
        self.prompt_program = pips(cost)?;
        self.payment_subject(player, payment)?;
        if let CostComponent::TapPays { tapped, options } = &payment.owed[0] {
            self.scene.prompt_kind = PromptKind::ChooseTapPayment.word();
            let focus = self.card(*tapped)?;
            return self.offers(actions, |_, action| {
                let Action::ChooseMode { mode, .. } = action else {
                    return Err(unsupported(action));
                };
                let paid = options
                    .iter()
                    .find(|paid| paid.mode() == *mode)
                    .ok_or_else(|| unsupported(action))?;
                Ok((vec![tap_payment(cost, *paid)?], vec![focus]))
            });
        }

        self.scene.prompt_kind = PromptKind::PayMana.word();
        let candidates: Vec<_> = actions
            .iter()
            .filter_map(|action| match action {
                Action::WaterbendTap { permanent, .. } => Some(*permanent),
                _ => None,
            })
            .collect();
        let payments: HashMap<_, _> = self
            .game
            .help_tap_payments(player, payment, &candidates)
            .into_iter()
            .collect();
        self.offers(actions, |view, action| match action {
            Action::PayCost { .. } => Ok((vec![OfferRole::Pay.bare()], vec![])),
            Action::WaterbendTap { permanent, .. } => {
                let options = payments.get(permanent).ok_or_else(|| unsupported(action))?;
                let operands = options
                    .iter()
                    .map(|paid| tap_payment(cost, *paid))
                    .collect::<Result<_, _>>()?;
                Ok((operands, vec![view.target(Target::Permanent(*permanent))]))
            }
            _ => view.permanent_ability_offer(action),
        })
    }

    fn resolution_payment(
        &mut self,
        payment: &PaymentProgress,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::ResolutionPayment.word();
        self.prompt_program = resolution_costs(payment)?;
        let paid = effect_program(&payment.if_paid)?;
        let declined = effect_program(&payment.if_declined)?;
        self.offers(actions, |view, action| {
            let (role, focus) = match action {
                Action::Decline { .. } => {
                    let mut operands = vec![OfferRole::Decline.text(declined.clone())];
                    let mut focus = vec![];
                    if let Some(target) = payment.counters_on_decline {
                        operands.push(OfferRole::CounterOnDecline.bare());
                        focus.push(view.target(target));
                    }
                    return Ok((operands, focus));
                }
                Action::PayCost { .. } => (OfferRole::Pay, vec![]),
                Action::SelectCard { object, .. } => {
                    (OfferRole::SelectCard, vec![view.card(*object)?])
                }
                Action::WaterbendTap { permanent, .. } => (
                    OfferRole::Waterbend,
                    vec![view.target(Target::Permanent(*permanent))],
                ),
                _ => return view.permanent_ability_offer(action),
            };
            let mut operands = vec![role.text(paid.clone())];
            if payment.spends.is_some() {
                operands.push(OfferRole::OnceEachTurn.bare());
            }
            Ok((operands, focus))
        })
    }

    fn mana_producer(&mut self, object: ObjectId, role: EdgeRole) -> Option<usize> {
        let node = if let Some(&node) = self.cards.get(&object) {
            node
        } else {
            let reference = self.game.visible_reference(object, self.viewer);
            if reference == Default::default() {
                return None;
            }
            self.reference_node(reference.definition)
        };
        self.prompt_edges.push((role, node));
        Some(node)
    }

    fn upfront_subject(
        &mut self,
        player: PlayerId,
        permanent: PermanentId,
        activation: &ManaUpfrontActivation,
    ) -> Result<usize, AgentError> {
        // Payment can change the source's abilities. Show the terms the engine retained.
        let mut costs = Vec::new();
        if let Some(tap) = &activation.tap_cost {
            costs.push(PaymentCost::Tap(tap.clone(), Toward::Printed));
        }
        if activation.tap_source {
            costs.push(PaymentCost::source(How::Tapped));
        }
        if let Some((kind, count)) = activation.remove_counters {
            costs.push(PaymentCost::RemoveCounters {
                from: ObjectSelector::This,
                kind,
                count,
            });
        }
        if let Some((kind, count)) = activation.add_counters {
            costs.push(PaymentCost::AddCounters { kind, count });
        }
        if activation.life_cost > 0 {
            costs.push(PaymentCost::Life(activation.life_cost));
        }
        if activation.sacrifice_source {
            costs.push(PaymentCost::source(How::Sacrificed));
        }
        let terms = ActivatedAbilityDefinition {
            mana_cost: activation.mana_cost.clone(),
            costs,
            effects: std::iter::once(&activation.output)
                .chain(&activation.suffix)
                .cloned()
                .collect(),
            ..Default::default()
        };
        Ok(self.announce_activation(
            player,
            ActivationSource::Permanent(permanent),
            activation_program(&terms, None)?,
            0,
        ))
    }

    fn mana_upfront(
        &mut self,
        suspended: &SuspendedResolution,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let Decision::ManaUpfront {
            player,
            permanent,
            activation,
            tap_remaining,
            resume,
            ..
        } = &suspended.decision
        else {
            unreachable!("expected a mana activation fee");
        };
        self.upfront_subject(*player, *permanent, activation)?;
        self.interrupted_payment(*player, suspended, resume.as_deref())?;
        if *tap_remaining > 0 {
            let tap = activation.tap_cost.as_ref().expect("counted tap cost");
            return self.tap_cost(actions, &tap.predicate, *tap_remaining, Toward::Printed);
        }

        self.scene.prompt_kind = PromptKind::PayMana.word();
        self.prompt_program = pips(&activation.mana_cost)?;
        self.offers(actions, |view, action| match action {
            Action::PayCost { .. } => Ok((vec![OfferRole::Pay.bare()], vec![])),
            _ => view.permanent_ability_offer(action),
        })
    }

    fn interrupted_payment(
        &mut self,
        player: PlayerId,
        suspended: &SuspendedResolution,
        mut caller: Option<&Decision>,
    ) -> Result<(), AgentError> {
        let mut paying = false;
        // A mana activation can pay the fee of another activation. Keep
        // each balance with its own subject, including any outer spell.
        while let Some(decision) = caller.take() {
            let (node, cost) = match decision {
                Decision::ManaUpfront {
                    player,
                    permanent,
                    activation,
                    resume,
                    ..
                } => {
                    caller = resume.as_deref();
                    let node = self.upfront_subject(*player, *permanent, activation)?;
                    (node, pips(&activation.mana_cost)?)
                }
                Decision::Payment(payment) => {
                    let node = self.resolving_node(&suspended.frame, decision)?;
                    self.prompt_edges.push((EdgeRole::Resolves, node));
                    (node, resolution_costs(payment)?)
                }
                _ => break,
            };
            self.scene.nodes[node].programs.push(cost);
            paying = true;
        }
        if let Some((payer, payment, CostComponent::Mana { cost, .. })) = self.game.paying() {
            if payer == player {
                let node = self.payment_subject(player, payment)?;
                self.scene.nodes[node].programs.push(pips(cost)?);
                paying = true;
            }
        }
        if paying {
            let node = self.target(Target::Player(player));
            let NodeData::Player(seat) = &mut self.scene.nodes[node].data else {
                unreachable!("Scene player target");
            };
            seat.payer = 1;
        }
        Ok(())
    }

    fn mana_choice(
        &mut self,
        suspended: &SuspendedResolution,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let Decision::ManaChoice {
            player,
            choices,
            production,
            resume,
        } = &suspended.decision
        else {
            unreachable!("expected a mana choice");
        };
        self.scene.prompt_kind = PromptKind::AddMana.word();
        let source = match production {
            ManaProduction::Output { source, .. } => *source,
            ManaProduction::Bonus {
                source,
                tapped,
                produced,
                ..
            } => {
                self.mana_producer(*tapped, EdgeRole::TriggeredBy);
                self.prompt_program = program(produced)?;
                Some(*source)
            }
        };
        let focus: Vec<_> = source
            .and_then(|object| self.mana_producer(object, EdgeRole::Source))
            .into_iter()
            .collect();
        self.interrupted_payment(*player, suspended, resume.as_deref())?;
        self.offers(actions, |_, action| {
            let Action::ChooseMode { mode, .. } = action else {
                return Err(unsupported(action));
            };
            let mana = choices.get(*mode).ok_or_else(|| unsupported(action))?;
            Ok((vec![OfferRole::AddMana.text(program(mana)?)], focus.clone()))
        })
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
                let ability = &chars.activated_abilities[*ability_index];
                let mut focus = vec![self.target(Target::Permanent(*permanent))];
                if ability.has_grantor_cost() {
                    let grant = ability
                        .granted_by
                        .ok_or_else(|| AgentError("missing Scene activation grantor".into()))?;
                    focus.push(self.card(grant.grantor)?);
                }
                (
                    OfferRole::Activate,
                    activation_program(ability, None)?,
                    focus,
                )
            }
            _ => return Err(unsupported(a)),
        };
        Ok((vec![role.text(body)], focus))
    }

    pub(super) fn offers(
        &mut self,
        actions: &[Action],
        mut read: impl FnMut(&mut Self, &Action) -> Result<(Vec<Operand>, Vec<usize>), AgentError>,
    ) -> Result<(), AgentError> {
        for (action, native) in actions.iter().enumerate() {
            let (operands, focus) = read(self, native)?;
            self.scene.offers.push(Offer {
                action,
                action_type: native.action_type() as i32,
                declared: native.declared().unwrap_or(false),
                operands,
                focus,
            });
        }
        Ok(())
    }

    fn modes(&mut self, actions: &[Action], modes: &[Vec<Effect>]) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::Modes.word();
        self.offers(actions, |_, action| {
            Ok((
                vec![match action {
                    Action::ChooseMode { mode, .. } => {
                        OfferRole::Bullet.text(effect_program(&modes[*mode])?)
                    }
                    Action::Decline { .. } => OfferRole::Finish.bare(),
                    _ => return Err(unsupported(action)),
                }],
                vec![],
            ))
        })
    }

    fn announce_x(&mut self, actions: &[Action]) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::AnnounceX.word();
        self.offers(actions, |_, action| match action {
            Action::ChooseMode { mode, .. } => {
                Ok((vec![OfferRole::X.text(program(mode)?)], vec![]))
            }
            _ => Err(unsupported(action)),
        })
    }

    fn choose_target(
        &mut self,
        actions: &[Action],
        text: &Instructions<'_>,
        requirement: usize,
    ) -> Result<(), AgentError> {
        let (instruction, operand) = text.prompt(requirement)?;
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

    fn divide_targets(
        &mut self,
        actions: &[Action],
        text: &Instructions<'_>,
        requirement: usize,
        target: Target,
        remaining: i32,
    ) -> Result<(), AgentError> {
        (self.prompt_program, self.prompt_operand) = text.prompt(requirement)?;
        self.prompt_program.extend(number(remaining));
        self.scene.prompt_kind = PromptKind::DivideTargets.word();
        let focus = self.target(target);
        self.prompt_edges.push((EdgeRole::Target, focus));
        self.offers(actions, |_, action| {
            let Action::ChooseMode { mode, .. } = action else {
                return Err(unsupported(action));
            };
            let amount = *mode as i32;
            Ok((
                vec![
                    OfferRole::AssignShare.text(number(amount)),
                    OfferRole::Remaining.text(number(remaining - amount)),
                ],
                vec![focus],
            ))
        })
    }

    fn retarget(
        &mut self,
        object: &Retargeted,
        chosen: &[Target],
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let game = self.game;
        let item = game
            .retargeted_stack_object(object)
            .ok_or_else(|| AgentError("missing Scene retarget subject".into()))?;
        let copy_face = match object {
            Retargeted::Copy(copy) => copy.face.as_ref(),
            Retargeted::Stack(_) => None,
        };
        let text = Instructions::stack(game, item, copy_face);
        let node = match object {
            Retargeted::Stack(target) => self.targets[target],
            Retargeted::Copy(copy) => {
                let node = self.stack_node(item, 0, copy_face)?;
                let original = copy.original();
                if game.stack_index_of(original).is_some() {
                    self.edge(node, self.targets[&original], EdgeRole::CopiedFrom);
                }
                self.stack_links(node, item, &text)?;
                node
            }
        };
        let slot = chosen.len();
        let inherited = item
            .targets()
            .get(slot)
            .copied()
            .ok_or_else(|| AgentError("missing Scene inherited target".into()))?;
        let requirement = item.target_clause(slot);
        let amounts = TargetAmounts::stack(item);
        self.bind_target(
            node,
            &text,
            requirement,
            inherited,
            EdgeRole::InheritedTarget,
        )?
        .amount = amounts.get(slot);
        for (slot, &target) in chosen.iter().enumerate() {
            self.bind_target(
                node,
                &text,
                item.target_clause(slot),
                target,
                EdgeRole::Selected,
            )?
            .amount = amounts.get(slot);
        }
        self.prompt_edges.push((EdgeRole::About, node));
        (self.prompt_program, self.prompt_operand) = text.prompt(requirement)?;
        self.scene.prompt_kind = PromptKind::Retarget.word();
        self.offers(actions, |view, action| {
            let (role, target) = match action {
                Action::ChooseTarget { target, .. } => (OfferRole::Target, *target),
                Action::Decline { .. } => (OfferRole::KeepTarget, inherited),
                _ => return Err(unsupported(action)),
            };
            Ok((vec![role.bare()], vec![view.target(target)]))
        })
    }

    fn select_cards(
        &mut self,
        actions: &[Action],
        take: Operand,
        finish: Option<Operand>,
    ) -> Result<(), AgentError> {
        self.offers(actions, |view, action| match action {
            Action::SelectCard { object, .. } => {
                Ok((vec![take.clone()], vec![view.card(*object)?]))
            }
            Action::Decline { .. } => Ok((
                vec![finish.clone().ok_or_else(|| unsupported(action))?],
                vec![],
            )),
            _ => Err(unsupported(action)),
        })
    }

    fn learn(&mut self, actions: &[Action], player: PlayerId) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::Learn.word();
        let learner = self.target(Target::Player(player));
        self.prompt_edges.push((EdgeRole::SelectsFrom, learner));
        let draw = effect_program(&[Effect::draw_cards(1.into())])?;
        let hand = program(&ZoneType::Hand)?;
        self.offers(actions, |view, action| {
            let (operand, focus) = match action {
                Action::LearnDiscard { object, .. } => (
                    OfferRole::LearnDiscard.text(draw.clone()),
                    vec![view.card(*object)?],
                ),
                // Only a published retrieval for the owner grants this outside-game join.
                Action::LearnTakeLesson { object, player } if *player == view.viewer => {
                    let state = &view.game.state;
                    let card = state.card_id(*object).ok_or_else(|| unsupported(action))?;
                    let node = view.node(
                        NodeData::Card(Card {
                            zone: 0,
                            viewer_owns: 1,
                        }),
                        Some(state.cards[card].definition),
                        vec![],
                    );
                    (OfferRole::LearnTakeLesson.text(hand.clone()), vec![node])
                }
                Action::Decline { .. } => (OfferRole::Decline.bare(), vec![]),
                _ => return Err(unsupported(action)),
            };
            Ok((vec![operand], focus))
        })
    }

    fn inspected_cards(&mut self, node: usize, looked: &[ObjectId]) -> Result<(), AgentError> {
        for (rank, &object) in looked.iter().enumerate() {
            let card = self.card(object)?;
            self.edge(node, card, EdgeRole::Inspected).operand = rank;
        }
        Ok(())
    }

    fn scry(
        &mut self,
        node: usize,
        actions: &[Action],
        looked: &[ObjectId],
        top: &[ObjectId],
        bottom: &[ObjectId],
    ) -> Result<(), AgentError> {
        self.scene.prompt_kind = PromptKind::Scry.word();
        self.inspected_cards(node, looked)?;
        let top_word = program(&LibraryEnd::Top)?;
        let bottom_word = program(&LibraryEnd::Bottom)?;
        for (draft, destination, to_bottom) in
            [(top, &top_word, false), (bottom, &bottom_word, true)]
        {
            if draft.is_empty() {
                continue;
            }
            let span = self.instruction_span(node, destination.clone());
            for (index, &object) in draft.iter().enumerate() {
                let card = self.card(object)?;
                // The bottom draft is built deepest first. Both edges use draw order.
                let rank = if to_bottom {
                    draft.len() - 1 - index
                } else {
                    index
                };
                self.instruction_edge(node, span, EdgeRole::Ordered, card, rank);
            }
        }
        self.offers(actions, |view, action| {
            let Action::ScryCard {
                object, to_bottom, ..
            } = action
            else {
                return Err(unsupported(action));
            };
            let destination = if *to_bottom { &bottom_word } else { &top_word };
            Ok((
                vec![OfferRole::OrderCard.text(destination.clone())],
                vec![view.card(*object)?],
            ))
        })
    }

    fn pending_trigger(
        &mut self,
        trigger: &PendingTrigger,
        rule: TriggerRule<'_>,
    ) -> Result<usize, AgentError> {
        let node = self.announced_ability(
            trigger.controller,
            Some(self.game.pending_trigger_definition(trigger)),
            program(&rule.shown(trigger.final_modes()))?,
            trigger.x,
        );
        self.object_edge(node, trigger.source_object(), EdgeRole::Source);
        self.triggering_edge(node, trigger.context);
        Ok(node)
    }

    fn trigger_placement(
        &mut self,
        placement: &TriggerPlacement,
        kind: ActionSpaceKind,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let game = self.game;
        let rule = |trigger| {
            game.pending_trigger_rule(trigger)
                .ok_or_else(|| AgentError("missing Scene trigger rule".into()))
        };
        let mut waiting = HashMap::new();
        for trigger in placement
            .remaining
            .iter()
            .filter(|t| placement.in_current_group(t))
        {
            let node = self.pending_trigger(trigger, rule(trigger)?)?;
            waiting.insert(trigger.id, node);
        }
        if let Some(trigger) = &placement.placing {
            let rule = rule(trigger)?;
            let node = self.pending_trigger(trigger, rule)?;
            self.prompt_edges.push((EdgeRole::About, node));
            if kind == ActionSpaceKind::Modal {
                let modes = rule
                    .modes()
                    .ok_or_else(|| AgentError("missing Scene trigger modes".into()))?;
                return self.modes(actions, &modes.modes);
            }
            let text = Instructions::new(rule.effects, &trigger.chosen_modes);
            self.bind(
                node,
                &text,
                &trigger.targets,
                &trigger.target_req_indices,
                TargetAmounts::default(),
            )?;
            return self.choose_target(actions, &text, trigger.requirement_index);
        }
        self.scene.prompt_kind = PromptKind::OrderTriggers.word();
        self.offers(actions, |_, action| {
            let Action::ChooseTrigger { trigger_id, .. } = action else {
                return Err(unsupported(action));
            };
            let node = waiting.get(trigger_id).copied().ok_or_else(|| {
                AgentError("Scene offer names a trigger outside the group".into())
            })?;
            Ok((vec![OfferRole::PlaceTrigger.bare()], vec![node]))
        })
    }

    pub(super) fn decision(
        &mut self,
        kind: ActionSpaceKind,
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let game = self.game;
        if let Some(opening) = game.state.opening() {
            self.scene.prompt_kind = match opening.stage {
                OpeningStage::Declare => PromptKind::OpeningHand,
                OpeningStage::Bottom => {
                    self.prompt_program = program(&opening.remaining_to_bottom())?;
                    PromptKind::OpeningBottom
                }
                OpeningStage::Enter => PromptKind::OpeningEntry,
            }
            .word();
            return self.offers(actions, |view, action| {
                let (role, focus) = match opening
                    .choice(action)
                    .ok_or_else(|| unsupported(action))?
                {
                    OpeningChoice::Keep => (OfferRole::KeepHand, vec![]),
                    OpeningChoice::Mulligan => (OfferRole::Mulligan, vec![]),
                    OpeningChoice::Bottom(card) => (OfferRole::BottomCard, vec![view.card(card)?]),
                    OpeningChoice::Enter(card) => {
                        (OfferRole::BeginOnBattlefield, vec![view.card(card)?])
                    }
                    OpeningChoice::Finish => (OfferRole::Finish, vec![]),
                };
                Ok((vec![role.bare()], focus))
            });
        }
        if let Some(suspended) = game.state.suspended_decision.as_ref() {
            match &suspended.decision {
                Decision::Modal { modes, .. } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    return self.modes(actions, modes);
                }
                Decision::Retarget { object, chosen, .. } => {
                    let node = self.resolving_node(&suspended.frame, &suspended.decision)?;
                    self.prompt_edges.push((EdgeRole::Resolves, node));
                    return self.retarget(object, chosen, actions);
                }
                Decision::SelectCards {
                    from,
                    selected,
                    min,
                    max,
                    effects,
                    if_declined,
                    distinct_names,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    let is_search = from
                        .as_ref()
                        .is_some_and(|from| from.zone == ZoneType::Library);
                    self.scene.prompt_kind = if *distinct_names {
                        PromptKind::SearchDistinctNames
                    } else if is_search {
                        PromptKind::SearchLibrary
                    } else {
                        PromptKind::SelectCards
                    }
                    .word();
                    self.prompt_program = program(&(
                        from.as_ref().map(|from| (from.zone, &from.predicate)),
                        min.saturating_sub(selected.len()),
                        max - selected.len(),
                    ))?;
                    if let Some(from) = from {
                        let owner = self.target(Target::Player(from.owner));
                        let role = if is_search {
                            EdgeRole::Searches
                        } else {
                            EdgeRole::SelectsFrom
                        };
                        self.prompt_edges.push((role, owner));
                    }
                    for &object in selected {
                        let card = self.card(object)?;
                        self.prompt_edges.push((EdgeRole::Selected, card));
                    }
                    let take = effect_program(effects)?;
                    let finish = if selected.is_empty() && !distinct_names {
                        OfferRole::Decline.text(effect_program(if_declined)?)
                    } else {
                        OfferRole::Finish.text(take.clone())
                    };
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.text(take),
                        Some(finish),
                    );
                }
                Decision::LookAndSelect {
                    random_order,
                    reveal,
                    to_battlefield,
                    looked,
                    predicate,
                    selected,
                    min_select,
                    max_select,
                    ..
                } => {
                    let node = self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::LookAndSelect.word();
                    // The live predicate already includes any computed mana value bound.
                    self.prompt_program = program(&Effect::LookAndSelect {
                        random_order: *random_order,
                        reveal: *reveal,
                        to_battlefield: *to_battlefield,
                        look: (looked.len() as i32).into(),
                        min_select: min_select.saturating_sub(*selected),
                        max_select: max_select - selected,
                        predicate: predicate.clone(),
                        max_mana_value: None,
                    })?;
                    self.inspected_cards(node, looked)?;
                    let destination = if *to_battlefield {
                        ZoneType::Battlefield
                    } else {
                        ZoneType::Hand
                    };
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.text(program(&(destination, reveal))?),
                        Some(
                            OfferRole::Decline.text(program(&(LibraryEnd::Bottom, random_order))?),
                        ),
                    );
                }
                Decision::Scry {
                    looked,
                    top,
                    bottom,
                    ..
                } => {
                    let node = self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    return self.scry(node, actions, looked, top, bottom);
                }
                Decision::ManifestDread { looked, .. } => {
                    let node = self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::ManifestDread.word();
                    self.inspected_cards(node, looked)?;
                    // The offer manifests its focus and mills the other inspected card.
                    let mut outcome = vec![EventWord::EntersFaceDown.word()];
                    outcome.extend(program(&ZoneType::Graveyard)?);
                    return self.select_cards(actions, OfferRole::SelectCard.text(outcome), None);
                }
                Decision::Surveil {
                    looked, graveyard, ..
                } => {
                    let node = self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::Surveil.word();
                    self.inspected_cards(node, looked)?;
                    for &object in graveyard {
                        let card = self.card(object)?;
                        self.edge(node, card, EdgeRole::Selected);
                    }
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.text(program(&ZoneType::Graveyard)?),
                        Some(OfferRole::Finish.text(program(&LibraryEnd::Top)?)),
                    );
                }
                Decision::OrderLibrary {
                    object_ids,
                    next,
                    end,
                    ..
                } => {
                    let node = self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::OrderLibrary.word();
                    self.prompt_program = program(end)?;
                    for (rank, &object) in object_ids[..*next].iter().enumerate() {
                        // Bottom-order offers omit cards already placed in the
                        // draft. The chooser inspected those same exact cards.
                        let card = if let Some(&card) = self.cards.get(&object) {
                            card
                        } else {
                            let record = &self.game.state[object];
                            let card = self.zone_card(
                                ZoneType::Library,
                                record.owner,
                                Some(record.definition_id),
                            );
                            self.cards.insert(object, card);
                            card
                        };
                        self.edge(node, card, EdgeRole::Ordered).operand = rank;
                    }
                    return self.select_cards(actions, OfferRole::OrderCard.bare(), None);
                }
                Decision::Discard {
                    remaining,
                    selected,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::Discard.word();
                    self.prompt_program = program(remaining)?;
                    for &object in selected {
                        let card = self.card(object)?;
                        self.prompt_edges.push((EdgeRole::Selected, card));
                    }
                    return self.select_cards(actions, OfferRole::SelectCard.bare(), None);
                }
                Decision::DiscardFromRevealedHand {
                    owner,
                    predicate,
                    optional,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::Discard.word();
                    self.prompt_program = program(&(1, ZoneType::Hand, predicate))?;
                    let owner = self.target(Target::Player(*owner));
                    self.prompt_edges.push((EdgeRole::SelectsFrom, owner));
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.bare(),
                        optional.then(|| OfferRole::Decline.bare()),
                    );
                }
                Decision::OpponentSplitsRevealed {
                    owner,
                    revealed,
                    chosen,
                    remaining,
                    effects,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::OpponentSplitsRevealed.word();
                    self.prompt_program = program(remaining)?;
                    let owner = self.target(Target::Player(*owner));
                    self.prompt_edges.push((EdgeRole::SelectsFrom, owner));
                    for &object in revealed {
                        let card = self.card(object)?;
                        let role = if chosen.contains(&object) {
                            EdgeRole::Selected
                        } else {
                            EdgeRole::SelectsFrom
                        };
                        self.prompt_edges.push((role, card));
                    }
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.text(effect_program(effects)?),
                        None,
                    );
                }
                Decision::LegendRule { keep, .. } => {
                    self.scene.prompt_kind = PromptKind::LegendRule.word();
                    for &object in keep {
                        let legend = self.card(object)?;
                        self.prompt_edges.push((EdgeRole::Selected, legend));
                    }
                    return self.select_cards(actions, OfferRole::KeepLegend.bare(), None);
                }
                Decision::Learn { player } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    return self.learn(actions, *player);
                }
                Decision::ChooseObject {
                    player,
                    effect,
                    optional,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::ChooseObject.word();
                    self.prompt_program = effect_program(std::slice::from_ref(effect.as_ref()))?;
                    let controller = self.target(Target::Player(*player));
                    self.prompt_edges.push((EdgeRole::SelectsFrom, controller));
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.text(self.prompt_program.clone()),
                        optional.then(|| OfferRole::Decline.bare()),
                    );
                }
                Decision::DistributeCounters {
                    kind, remaining, ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::DistributeCounters.word();
                    self.prompt_program = program(&(kind, remaining))?;
                    return self.select_cards(
                        actions,
                        OfferRole::PlaceCounter.text(program(&(kind, 1))?),
                        None,
                    );
                }
                Decision::ExileLinked {
                    owner,
                    zone,
                    predicate,
                    up_to,
                    grant,
                    grantee,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::ExileLinked.word();
                    self.prompt_program = program(&(zone, predicate, up_to, grant))?;
                    for (role, player) in
                        [(EdgeRole::ExileFrom, owner), (EdgeRole::MayCast, grantee)]
                    {
                        let node = self.target(Target::Player(*player));
                        self.prompt_edges.push((role, node));
                    }
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.bare(),
                        up_to.then(|| OfferRole::Decline.bare()),
                    );
                }
                Decision::Payment(payment) => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    return self.resolution_payment(payment, actions);
                }
                Decision::ChoosePaymentX { if_paid, .. } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::ChoosePaymentX.word();
                    let paid = OfferRole::Pay.text(effect_program(if_paid)?);
                    return self.offers(actions, |_, action| match action {
                        Action::ChooseMode { mode, .. } => Ok((
                            vec![OfferRole::X.text(program(mode)?), paid.clone()],
                            vec![],
                        )),
                        Action::Decline { .. } => Ok((vec![OfferRole::Decline.bare()], vec![])),
                        _ => Err(unsupported(action)),
                    });
                }
                Decision::AssignCombatDamage { pass, assigned, .. } => {
                    return self.combat_damage(*pass, assigned, actions);
                }
                Decision::OrderReplacement { candidates, .. } => {
                    return self.replacement_order(&suspended.frame, candidates, actions);
                }
                Decision::EnterAsCopy {
                    replacement_index, ..
                } => {
                    return self.entry_copy(&suspended.frame, *replacement_index, actions);
                }
                Decision::EnterAttacking { .. } => {
                    return self.entry_attack(&suspended.frame, actions);
                }
                Decision::OrderEntryChoices { questions, .. } => {
                    return self.entry_order(&suspended.frame, questions, actions);
                }
                Decision::ChooseEntryValue {
                    question, scope, ..
                } => {
                    return self.entry_value(&suspended.frame, question.kind, *scope, actions);
                }
                Decision::NameCard { .. } => {
                    return self.name_card(&suspended.frame, &suspended.decision, actions);
                }
                Decision::SearchNamed {
                    owner,
                    name,
                    remaining,
                    any_number,
                    ..
                } => {
                    self.resolving_choice(&suspended.frame, &suspended.decision)?;
                    self.scene.prompt_kind = PromptKind::SearchNamed.word();
                    self.prompt_program = program(&(remaining, any_number))?;
                    if let Some(name) = name {
                        self.prompt_program
                            .push(name_word(name, &default_content_pack().name_candidates()));
                    }
                    let owner = self.target(Target::Player(*owner));
                    self.prompt_edges.push((EdgeRole::Searches, owner));
                    return self.select_cards(
                        actions,
                        OfferRole::SelectCard.text(program(&ZoneType::Exile)?),
                        Some(OfferRole::Finish.bare()),
                    );
                }
                Decision::ManaUpfront { .. } => return self.mana_upfront(suspended, actions),
                Decision::ManaChoice { .. } => return self.mana_choice(suspended, actions),
                Decision::ManaSpend {
                    player,
                    cost,
                    completion,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::Spend.word();
                    self.prompt_program = pips(cost)?;
                    match completion.as_ref() {
                        SpendCompletion::Announced(payment) => {
                            self.payment_subject(*player, payment)?;
                        }
                        SpendCompletion::Upfront(upfront) => {
                            let Decision::ManaUpfront {
                                permanent,
                                activation,
                                resume,
                                ..
                            } = upfront.as_ref()
                            else {
                                unreachable!("expected a mana activation fee");
                            };
                            self.upfront_subject(*player, *permanent, activation)?;
                            self.interrupted_payment(*player, suspended, resume.as_deref())?;
                        }
                        SpendCompletion::Resolution(_) => {
                            self.resolving_choice(&suspended.frame, &suspended.decision)?;
                        }
                        SpendCompletion::Foretell(card) => {
                            let subject = self.card(game.state.object_of(*card))?;
                            self.prompt_edges.push((EdgeRole::About, subject));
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
                Decision::CastDuringResolution { offer, .. } => {
                    return self.cast_during_resolution(suspended, offer, actions);
                }
                Decision::PartitionPiles {
                    looked,
                    face_up,
                    next,
                    public,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::Partition.word();
                    self.prompt_edges
                        .push((EdgeRole::About, self.card(looked[*next])?));
                    let roles = if *public {
                        [OfferRole::FirstPile, OfferRole::SecondPile]
                    } else {
                        [OfferRole::FaceUp, OfferRole::FaceDown]
                    };
                    return self.offers(actions, |view, a| {
                        let Action::ChooseMode { mode, .. } = a else {
                            return Err(unsupported(a));
                        };
                        let focus = pile_members(&looked[..*next], face_up, *mode)
                            .map(|id| view.card(id))
                            .collect::<Result<_, _>>()?;
                        Ok((vec![roles[*mode].bare()], focus))
                    });
                }
                Decision::ChoosePile {
                    looked,
                    face_up,
                    owner,
                    public,
                    ..
                } => {
                    self.scene.prompt_kind = PromptKind::ChoosePile.word();
                    let entitled = *public || game.shares_information(self.viewer, *owner);
                    let roles = if *public {
                        [OfferRole::FirstPile, OfferRole::SecondPile]
                    } else {
                        [OfferRole::FaceUp, OfferRole::FaceDown]
                    };
                    return self.offers(actions, |view, a| {
                        let Action::ChooseMode { mode, .. } = a else {
                            return Err(unsupported(a));
                        };
                        let count = if *mode == 0 {
                            face_up.len()
                        } else {
                            looked.len() - face_up.len()
                        };
                        let focus = if *mode == 0 {
                            face_up
                                .iter()
                                .map(|id| view.card(*id))
                                .collect::<Result<_, _>>()?
                        } else if entitled {
                            pile_members(looked, face_up, *mode)
                                .map(|id| view.card(id))
                                .collect::<Result<_, _>>()?
                        } else {
                            vec![]
                        };
                        Ok((vec![roles[*mode].text(program(&count)?)], focus))
                    });
                }
                _ => return Err(AgentError("unsupported suspended Scene decision".into())),
            }
        }
        match (
            game.pending_choice.as_ref(),
            game.state.trigger_placement.as_deref(),
        ) {
            (
                Some(PendingChoice::AnnounceX {
                    player,
                    object,
                    cast,
                }),
                _,
            ) => {
                self.announce(*object, *player, *cast, &[])?;
                self.announce_x(actions)
            }
            (
                Some(PendingChoice::ActivationX {
                    player,
                    permanent,
                    ability,
                    ..
                }),
                _,
            ) => {
                self.announce_activation(
                    *player,
                    ActivationSource::Permanent(*permanent),
                    activation_program(ability, None)?,
                    0,
                );
                self.announce_x(actions)
            }
            (
                Some(PendingChoice::KickerChoice {
                    player,
                    object,
                    cast,
                }),
                _,
            ) => {
                let card = &game.state[*object];
                self.announce(*object, *player, *cast, &[])?;
                self.scene.prompt_kind = PromptKind::CastCost.word();
                self.prompt_program = program(&cast.spell(card).additional_costs)?;
                self.offers(actions, |_, action| {
                    let (pay, role) = match action {
                        Action::PayCost { .. } => (true, OfferRole::Pay),
                        Action::Decline { .. } => (false, OfferRole::Decline),
                        _ => return Err(unsupported(action)),
                    };
                    let choice = cast.with_optional_cost(card, pay);
                    let mana = game
                        .effective_spell_cost(*player, *object, choice, None)
                        .ok_or_else(|| AgentError("missing offered Scene cast cost".into()))?;
                    Ok((vec![role.text(pips(&mana)?)], vec![]))
                })
            }
            (
                Some(PendingChoice::AdditionalCost {
                    player,
                    object,
                    cast,
                }),
                _,
            ) => {
                self.scene.prompt_kind = PromptKind::AdditionalCost.word();
                self.announce(*object, *player, *cast, &[])?;
                let branches = game.spell_cost_branches(*object, *cast);
                self.offers(actions, |_, action| {
                    let Action::ChooseMode { mode, .. } = action else {
                        return Err(unsupported(action));
                    };
                    let branch = branches.get(*mode).ok_or_else(|| unsupported(action))?;
                    Ok((vec![OfferRole::Pay.text(program(branch)?)], vec![]))
                })
            }
            (
                Some(PendingChoice::AnnounceHybrid {
                    player,
                    object,
                    cast,
                }),
                _,
            ) => {
                self.scene.prompt_kind = PromptKind::AnnounceHybrid.word();
                self.announce(*object, *player, *cast, &[])?;
                let options = game
                    .hybrid_options(*object, *cast)
                    .expect("hybrid announcement");
                self.prompt_program = program(&options)?;
                self.offers(actions, |_, action| {
                    let Action::ChooseMode { mode, .. } = action else {
                        return Err(unsupported(action));
                    };
                    let option = options.get(*mode).ok_or_else(|| unsupported(action))?;
                    Ok((vec![OfferRole::Pay.text(program(option)?)], vec![]))
                })
            }
            (Some(PendingChoice::Pay { player, payment }), _) => {
                let (power, toward, selected) = match &payment.owed[0] {
                    CostComponent::Mana { .. } | CostComponent::TapPays { .. } => {
                        return self.announced_mana_payment(*player, payment, actions);
                    }
                    CostComponent::Sacrifice(cost, toward) => {
                        self.scene.prompt_kind = PromptKind::SacrificeCost.word();
                        self.prompt_program = program(&(&cost.predicate, cost.another, toward))?;
                        self.payment_subject(*player, payment)?;
                        let (mana, _) = payment.mana();
                        let after_sacrifice = pips(mana)?;
                        return self.offers(actions, |view, action| match action {
                            Action::SelectCard { object, .. } => Ok((
                                vec![OfferRole::Sacrifice.text(after_sacrifice.clone())],
                                vec![view.card(*object)?],
                            )),
                            _ => Err(unsupported(action)),
                        });
                    }
                    CostComponent::Tap(cost, toward) => {
                        self.payment_subject(*player, payment)?;
                        return self.tap_cost(actions, &cost.predicate, cost.count, *toward);
                    }
                    component @ (CostComponent::Discard | CostComponent::DiscardMatching(_)) => {
                        self.scene.prompt_kind = PromptKind::DiscardCost.word();
                        let predicate = match component {
                            CostComponent::DiscardMatching(predicate) => Some(predicate.as_ref()),
                            _ => None,
                        };
                        self.prompt_program = program(&(1, ZoneType::Hand, predicate))?;
                        self.payment_subject(*player, payment)?;
                        return self.select_cards(actions, OfferRole::SelectCard.bare(), None);
                    }
                    CostComponent::Behold(predicate) => {
                        self.scene.prompt_kind = PromptKind::Behold.word();
                        self.prompt_program = program(predicate)?;
                        self.prompt_program.extend(pips(payment.mana().0)?);
                        self.payment_subject(*player, payment)?;
                        return self.offers(actions, |view, action| {
                            let Action::SelectCard { object, .. } = action else {
                                return Err(unsupported(action));
                            };
                            let role = if game.state.zones.zone_of(*object) == Some(ZoneType::Hand)
                            {
                                OfferRole::RevealToBehold
                            } else {
                                OfferRole::Behold
                            };
                            Ok((vec![role.bare()], vec![view.card(*object)?]))
                        });
                    }
                    CostComponent::TapPower {
                        power,
                        toward,
                        selected,
                    } => (power, toward, selected),
                    _ => return Err(AgentError("unsupported announced Scene cost".into())),
                };
                self.scene.prompt_kind = match toward {
                    Toward::Crew => PromptKind::Crew,
                    Toward::Saddle => PromptKind::Saddle,
                    _ => return Err(AgentError("unknown Scene tap-for-power cost".into())),
                }
                .word();
                self.prompt_program = program(power)?;
                let ability = self.payment_subject(*player, payment)?;
                for &object in selected {
                    self.object_edge(ability, object, EdgeRole::Selected);
                }
                self.offers(actions, |view, action| match action {
                    Action::SelectCard { object, .. } => {
                        Ok((vec![OfferRole::Tap.bare()], vec![view.card(*object)?]))
                    }
                    Action::PayCost { .. } => Ok((vec![OfferRole::Finish.bare()], vec![])),
                    _ => Err(unsupported(action)),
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
                self.modes(actions, &face.spell_modes().expect("announced modes").modes)
            }
            (Some(PendingChoice::ChooseTargets { targeting: t, .. }), _) => {
                let text = self.spell_targeting(t)?;
                self.choose_target(actions, &text, t.requirement_index)
            }
            (Some(PendingChoice::ActivatedTarget(t)), _) => {
                let text = self.activation_targeting(t)?;
                self.choose_target(actions, &text, t.requirement)
            }
            (Some(PendingChoice::DivideAmongTargets { player, spell }), _) => {
                let (_, text) = self.announced_spell(*player, spell)?;
                let slot = spell.target_shares.len();
                let total = spell.cast.spell(&game.state[spell.object]).division;
                self.divide_targets(
                    actions,
                    &text,
                    spell.target_req_indices.get(slot).copied().unwrap_or(0),
                    spell.targets[slot],
                    spell.remaining_shares(total) as i32,
                )
            }
            (
                Some(PendingChoice::DivideAmount {
                    slots,
                    next,
                    remaining,
                    parent,
                    ..
                }),
                _,
            ) => {
                let (text, requirement) = match parent.as_ref() {
                    DivisionParent::Spell(t) => (self.spell_targeting(t)?, t.requirement_index),
                    DivisionParent::Activation(t) => (self.activation_targeting(t)?, t.requirement),
                };
                self.divide_targets(
                    actions,
                    &text,
                    requirement,
                    parent.chosen()[slots[*next]],
                    *remaining,
                )
            }
            (None, Some(placement)) => self.trigger_placement(placement, kind, actions),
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
                let creature = self.target(Target::Permanent(creature));
                self.prompt_edges.push((EdgeRole::About, creature));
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
                if let Some(item) = game.state.stack_objects.last() {
                    self.prompt_edges
                        .push((EdgeRole::About, self.targets[&item.as_target()]));
                }
                self.offers(actions, |view, a| match a {
                    Action::PassPriority { .. } => Ok((vec![OfferRole::Pass.bare()], vec![])),
                    Action::TurnFaceUp { object, .. } => {
                        let cost = game.manifest_cost(*object).ok_or_else(|| unsupported(a))?;
                        Ok((
                            vec![OfferRole::TurnFaceUp.text(pips(cost)?)],
                            vec![view.card(*object)?],
                        ))
                    }
                    Action::Foretell { object, .. } => Ok((
                        vec![OfferRole::Foretell.text(pips(&ManaCost::parse(FORETELL_ACTION_COST))?)],
                        vec![view.card(*object)?],
                    )),
                    Action::ActivateCardAbility {
                        object,
                        ability_index,
                        player,
                    } => {
                        let card = game.state.card_of(*object).ok_or_else(|| unsupported(a))?;
                        let ability = game
                            .card_ability_in_zone(*player, card, *ability_index)
                            .ok_or_else(|| unsupported(a))?;
                        let cost = game.card_activation_cost(*player, card, ability);
                        Ok((
                            vec![OfferRole::Activate.text(activation_program(ability, Some(cost))?)],
                            vec![view.card(*object)?],
                        ))
                    }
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
                        let grant = match game.resolved_play_route(a) {
                            Some(PlayRoute::Grant(key))
                                if game.state.zones.zone_of(*object) == Some(ZoneType::Exile) =>
                            {
                                Some(
                                    game.grant_by_key(*object, key)
                                        .ok_or_else(|| unsupported(a))?,
                                )
                            }
                            _ => None,
                        };
                        if route.is_some() && grant.is_none() {
                            return Err(unsupported(a));
                        }
                        let role = if matches!(a, Action::PlayLand { .. }) {
                            OfferRole::Land
                        } else if grant.is_some_and(|g| g.prepared) {
                            OfferRole::CastPrepared
                        } else {
                            OfferRole::Cast
                        };
                        let permission = grant.filter(|g| !g.prepared).map(|g| (g, *player));
                        view.play_offer(*object, *profile, role, permission)
                    }
                    _ => view.permanent_ability_offer(a),
                })
            }
            _ => Err(AgentError("unsupported Scene decision".into())),
        }
    }
}

pub(super) fn unsupported(action: &Action) -> AgentError {
    AgentError(format!(
        "unsupported Scene offer {:?}",
        action.action_type()
    ))
}
