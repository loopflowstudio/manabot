//! Viewer-safe explanation of the existing one-action decision seam.
//!
//! `Game::decision_context` reads the engine's pending holders; it never stores
//! a second payment transaction or changes legality. These facts summarize the
//! acting player's already-observed actions and current legal decision, read
//! from the same [`crate::decision_view`] holder the built-in heuristic uses;
//! the frozen semantic observation/digest contract stays intact.

use crate::flow::decision_group::LibraryEnd as OrderedEnd;
use crate::flow::play::CastCostPrompt;
use crate::state::permission::PlayCost;
use crate::{
    agent::{
        ability_description::{
            cost_description, effects_description, flash_surcharge_description,
            predicate_description,
        },
        action::AgentError,
        continuation::hybrid_codes,
        effect_execution::{contribution_phrase, spent_mana_phrase},
        observation::spell_profile_code,
    },
    decision_view::{DecisionHolder, ProgramHolder, VisibleReference},
    experience::{
        DecisionContextView, DecisionObjectView, DecisionTargetView, KeepTargetView,
        ManaProgressView, OfferSubjectView, PaidView, RequiredNullable, RetargetSubjectView,
        RetargetView, StackRenderId, SubjectRef,
    },
    flow::{
        decision::{Decision, DecisionKind},
        game::{Game, PendingChoice},
        payment::{CostComponent, Help},
        retarget::Retargeted,
    },
    state::{
        card::{AdditionalCost, AlternativeCost, SpellProfile},
        game_object::{ObjectId, PlayerId, Target},
        mana::ManaCost,
        payment::{PaidWith, PaymentReceipt, Toward},
        stack_object::StackObject,
    },
};

fn cost_symbols(cost: &ManaCost) -> String {
    mana_symbols(
        cost.cost.map(u32::from),
        &hybrid_codes(cost),
        cost.phyrexian,
        cost.phyrexian_any,
    )
}

fn mana_symbols(
    amounts: [u32; 7],
    hybrids: &[[u8; 2]],
    phyrexian: [u8; 5],
    phyrexian_any: u8,
) -> String {
    let mut symbols = String::new();
    let colors = ["W", "U", "B", "R", "G", "C", "2"];
    if amounts[6] != 0 {
        symbols.push_str(&format!("{{{}}}", amounts[6]));
    }
    for (amount, symbol) in amounts[..6].iter().zip(colors) {
        for _ in 0..*amount {
            symbols.push_str(&format!("{{{symbol}}}"));
        }
    }
    for &[a, b] in hybrids {
        symbols.push_str(&format!(
            "{{{}/{}}}",
            colors[a as usize], colors[b as usize]
        ));
    }
    crate::agent::ability_description::append_phyrexian_symbols(
        &mut symbols,
        phyrexian,
        phyrexian_any,
    );
    if symbols.is_empty() {
        symbols.push_str("{0}");
    }
    symbols
}

impl Game {
    fn decision_object(&self, object: ObjectId) -> Option<DecisionObjectView> {
        self.state.live(object)?;
        let identity = self.observed_identity(object)?;
        let display_id = identity.reference.entity.0;
        Some(DecisionObjectView {
            entity_id: identity.visible_slot.unwrap_or(display_id),
            subject: SubjectRef::Object {
                id: identity.reference.into(),
            },
            display_id,
            label: self.observed_object_name(object),
        })
    }

    /// What `viewer` can see now of an object that paid toward a cost: the
    /// appearance that paid, or the one it became by its one move since (the
    /// exiled or discarded card).
    fn paid_object(&self, paid: ObjectId, viewer: PlayerId) -> Option<DecisionObjectView> {
        let now = if self.state.live(paid).is_some() {
            paid
        } else {
            self.state.zones.successor(paid)?
        };
        self.visible_reference(now, viewer).object?;
        self.decision_object(now)
    }

    fn decision_player(&self, player: PlayerId) -> DecisionObjectView {
        let id = self.state.players[player.0].id.0;
        DecisionObjectView {
            entity_id: id,
            subject: SubjectRef::Player {
                id: crate::experience::PlayerId(player.0 as u8),
            },
            display_id: id,
            label: format!("Seat {}", player.0 + 1),
        }
    }

    fn decision_target(&self, target: Target, viewer: PlayerId) -> Option<DecisionObjectView> {
        let visible = self.visible_target(target, viewer);
        if let Some(entry) = visible.stack {
            return Some(self.decision_stack_entry(entry));
        }
        if let Some(player) = visible.reference.player {
            return Some(self.decision_player(PlayerId(player)));
        }
        visible.reference.object?;
        match target {
            Target::Permanent(permanent) => self.decision_object(self.permanent_object(permanent)?),
            Target::GraveyardCard(object) | Target::ExiledCard(object) => {
                self.decision_object(object)
            }
            _ => None,
        }
    }

    /// The miracle cost of the card the pending decision asks to reveal.
    pub(crate) fn pending_miracle_cost(&self) -> Option<&ManaCost> {
        match &self.state.suspended_decision.as_ref()?.decision {
            Decision::Payment(progress) => progress.miracle_cost(),
            _ => None,
        }
    }

    pub(crate) fn stack_decision_label(&self, stacked: &StackObject) -> String {
        match stacked {
            StackObject::Spell(spell) => self.state[spell.object].name.clone(),
            ability => match ability.source_object() {
                Some(source) => format!("Ability of {}", self.observed_object_name(source)),
                None => "Player ability".to_string(),
            },
        }
    }

    fn decision_stack_entry(&self, stacked: &StackObject) -> DecisionObjectView {
        let id = stacked.id().0;
        DecisionObjectView {
            entity_id: id,
            subject: SubjectRef::Stack {
                id: StackRenderId(id.into()),
            },
            display_id: id,
            label: self.stack_decision_label(stacked),
        }
    }

    fn retarget_subject(&self, object: &Retargeted, viewer: PlayerId) -> RetargetSubjectView {
        match object {
            Retargeted::Stack(target) => {
                let stacked = self
                    .visible_target(*target, viewer)
                    .stack
                    .expect("a pending target change has a live stack entry");
                RetargetSubjectView::Stack {
                    id: StackRenderId(stacked.id().0.into()),
                    label: self.stack_decision_label(stacked),
                }
            }
            Retargeted::Copy(copy) => RetargetSubjectView::Copy {
                label: copy.face.as_ref().map_or_else(
                    || self.stack_decision_label(&copy.stacked),
                    |face| face.name.clone(),
                ),
                original: self
                    .visible_target(copy.original(), viewer)
                    .stack
                    .map(|entry| StackRenderId(entry.id().0.into())),
            },
        }
    }

    /// Exact subjects for each one-action offer, in native offer order.
    /// Only already-visible focus objects are eligible for this projection.
    pub fn decision_offer_subjects(&self, viewer: PlayerId) -> Vec<Vec<OfferSubjectView>> {
        self.try_decision_offer_subjects(viewer)
            .expect("valid decision offer subjects")
    }

    pub(crate) fn try_decision_offer_subjects(
        &self,
        viewer: PlayerId,
    ) -> Result<Vec<Vec<OfferSubjectView>>, AgentError> {
        use crate::agent::{action::Action, observation::Observation};
        let Some(space) = self.action_space() else {
            return Ok(Vec::new());
        };
        if space.player != Some(viewer) {
            return Ok(Vec::new());
        }
        let pending = self.state.suspended_decision.as_ref().map(|s| &s.decision);
        let mut observation: Option<Observation> = None;
        let visible = self.visible_objects(viewer);
        let mut subjects = Vec::with_capacity(space.actions.len());
        for action in &space.actions {
            let target = match (action, pending) {
                (Action::ChooseTarget { target, .. }, _) => Some(Some(*target)),
                (Action::Decline { .. }, Some(Decision::Retarget { object, chosen, .. })) => {
                    Some(self.inherited_target(object, chosen.len()))
                }
                _ => None,
            };
            if let Some(target) = target {
                subjects.push(
                    target
                        .and_then(|target| self.decision_target(target, viewer))
                        .into_iter()
                        .map(|object| OfferSubjectView {
                            role: "target".into(),
                            object,
                        })
                        .collect(),
                );
                continue;
            }
            let mut action_subjects = Vec::new();
            for (index, id) in Observation::action_focus(&visible, action)
                .iter()
                .enumerate()
            {
                let object = if let Some(player) = self
                    .state
                    .players
                    .iter()
                    .position(|player| player.id == *id)
                {
                    Some(self.decision_player(PlayerId(player)))
                } else if let Some((permanent, _)) =
                    self.state
                        .permanents
                        .iter()
                        .enumerate()
                        .find(|(_, permanent)| {
                            permanent
                                .as_ref()
                                .is_some_and(|permanent| permanent.id == *id)
                        })
                {
                    self.decision_target(
                        Target::Permanent(crate::state::game_object::PermanentId(permanent)),
                        viewer,
                    )
                } else {
                    if observation.is_none() {
                        observation = Some(Observation::try_board(self, viewer)?);
                    }
                    observation
                        .as_ref()
                        .expect("initialized observation")
                        .object_records()
                        .find(|card| card.id == id.0 as i32)
                        .and_then(|_| {
                            self.state
                                .latest_objects()
                                .find(|(_, object)| object.id == *id)
                                .and_then(|(object, _)| self.decision_object(object))
                        })
                };
                let Some(object) = object else {
                    continue;
                };
                let role = match action {
                    Action::PlayLand { .. }
                    | Action::CastSpell { .. }
                    | Action::ActivateAbility { .. }
                    | Action::ActivateCardAbility { .. }
                    | Action::TurnFaceUp { .. }
                    | Action::Foretell { .. }
                    | Action::Suspend { .. } => "source",
                    Action::DeclareAttacker {
                        attack: Some(_), ..
                    } if index == 0 => "source",
                    Action::DeclareAttacker {
                        attack: Some(_), ..
                    } => "target",
                    Action::DeclareBlocker { .. } if index > 0 => "target",
                    _ => "choice",
                };
                action_subjects.push(OfferSubjectView {
                    role: role.into(),
                    object,
                });
            }
            subjects.push(action_subjects);
        }
        Ok(subjects)
    }

    /// Viewer-safe live in-zone folded copies for each one-action offer, in
    /// native offer order. Objects hidden from `viewer` and outside-game
    /// sideboard entries (`LearnTakeLesson`, which stay in
    /// `Game::action_aliases` for lowering) are not emitted.
    pub fn decision_offer_aliases(&self, viewer: PlayerId) -> Vec<Vec<SubjectRef>> {
        let Some(space) = self.action_space() else {
            return Vec::new();
        };
        if space.player != Some(viewer) {
            return Vec::new();
        }
        let mut by_offer = vec![Vec::new(); space.actions.len()];
        let aliases = self.action_aliases();
        if aliases.is_empty() {
            return by_offer;
        }
        for &(offer_index, alias_object) in aliases {
            let Some(slot) = by_offer.get_mut(offer_index) else {
                continue;
            };
            if self
                .visible_reference(alias_object, viewer)
                .object
                .is_none()
            {
                continue;
            }
            if self.state.live(alias_object).is_none() {
                continue;
            }
            if let Some(identity) = self.observed_identity(alias_object) {
                slot.push(SubjectRef::Object {
                    id: identity.reference.into(),
                });
            }
        }
        by_offer
    }

    /// Public event identities captured before a transition so a permanent's
    /// later departure cannot turn a committed damage target into a guess.
    /// `object:<slot>` names each battlefield and graveyard appearance by the
    /// storage slot a committed `CardMoved` event reports, so a land played or
    /// a card discarded is named as the public object it became. Both zones
    /// are public to every viewer.
    ///
    /// `stack_source:<stack id>` names an ability's source while that exact
    /// appearance is still in a public zone (a permanent, a spell on the stack,
    /// or a card in a graveyard, exile or the command zone), so a board can
    /// show it without joining a later appearance of the same card (CR 400.7).
    /// A spell source carries the spell's own object id, the id its stack entry
    /// shows, and the link ends when the spell resolves or is countered.
    pub fn presentation_subjects(&self) -> std::collections::BTreeMap<String, SubjectRef> {
        let mut subjects = std::collections::BTreeMap::new();
        for (index, _) in self.state.players.iter().enumerate() {
            subjects.insert(
                format!("player:{index}"),
                SubjectRef::Player {
                    id: crate::experience::PlayerId(index as u8),
                },
            );
        }
        for index in 0..self.state.permanents.len() {
            if let Some(event) =
                self.permanent_event_ref(crate::state::game_object::PermanentId(index))
            {
                subjects.insert(
                    format!("permanent:{index}"),
                    SubjectRef::Object { id: event.into() },
                );
            }
        }
        for (index, _) in self.state.players.iter().enumerate() {
            let player = PlayerId(index);
            for zone in [
                crate::state::zone::ZoneType::Battlefield,
                crate::state::zone::ZoneType::Graveyard,
            ] {
                for object in self.state.zones.zone_objects(zone, player).iter() {
                    if let Some(identity) = self.observed_identity(*object) {
                        if let Some(slot) = identity.visible_slot {
                            subjects.insert(
                                format!("object:{slot}"),
                                SubjectRef::Object {
                                    id: identity.reference.into(),
                                },
                            );
                        }
                    }
                }
            }
        }
        for stacked in self.state.stack_objects.iter() {
            if matches!(stacked, crate::state::stack_object::StackObject::Spell(_)) {
                continue;
            }
            let Some(source) = stacked.source_object() else {
                continue;
            };
            let public = self
                .state
                .zones
                .zone_of(source)
                .is_some_and(|zone| zone.is_public());
            let Some(identity) = public.then(|| self.observed_identity(source)).flatten() else {
                continue;
            };
            if identity.visible_slot.is_some() {
                subjects.insert(
                    format!("stack_source:{}", stacked.id().0),
                    SubjectRef::Object {
                        id: identity.reference.into(),
                    },
                );
            }
        }
        subjects
    }

    /// Only the decision owner receives announcement/private continuation
    /// details. Other viewers receive the public owner/kind and committed facts.
    pub fn decision_context(&self, viewer: PlayerId) -> Option<DecisionContextView> {
        self.try_decision_context(viewer)
            .expect("valid decision context")
    }

    pub(crate) fn try_decision_context(
        &self,
        viewer: PlayerId,
    ) -> Result<Option<DecisionContextView>, AgentError> {
        let (holder, _) = self.try_decision_holder(viewer)?;
        let Some(mut view) = self.decision_context_from_holder(viewer, &holder)? else {
            return Ok(None);
        };
        view.recent_facts = self
            .state
            .events
            .iter()
            .skip(self.state.events.len().saturating_sub(64))
            .filter_map(|event| {
                use crate::flow::event::GameEvent;
                match event {
                    GameEvent::PermanentSacrificed {
                        object_id: object,
                        controller,
                        ..
                    } => Some(format!(
                        "Seat {} sacrificed {}.",
                        controller.0 + 1,
                        self.observed_object_name(*object)
                    )),
                    GameEvent::SpellCast {
                        object_id: object, ..
                    } => Some(format!(
                        "{} was cast; its announced costs are committed.",
                        self.state.source_base(*object).1.name
                    )),
                    GameEvent::SpellResolved { object_id: object } => Some(format!(
                        "{} finished resolving.",
                        self.state.source_base(*object).1.name
                    )),
                    GameEvent::SpellCountered {
                        object_id: object, ..
                    } => Some(format!(
                        "{} was countered.",
                        self.state.source_base(*object).1.name
                    )),
                    GameEvent::AbilityCountered {
                        source_object: Some(source_object),
                        ..
                    } => Some(format!(
                        "An ability of {} was countered.",
                        self.observed_object_name(*source_object)
                    )),
                    _ => None,
                }
            })
            .collect();
        let excess = view.recent_facts.len().saturating_sub(12);
        view.recent_facts.drain(..excess);
        Ok(Some(view))
    }

    /// Project current facts without the presentation-only event suffix.
    /// Capture separately admits policy history.
    pub(crate) fn decision_context_from_holder(
        &self,
        viewer: PlayerId,
        holder: &DecisionHolder,
    ) -> Result<Option<DecisionContextView>, AgentError> {
        let Some(space) = self.action_space() else {
            return Ok(None);
        };
        if self.is_game_over() {
            return Ok(None);
        }
        let Some((player, actor)) = space
            .actions
            .first()
            .map(|action| action.player())
            .zip(space.player)
        else {
            return Ok(None);
        };
        let mut view = DecisionContextView {
            pending: Vec::new(),
            actor: actor.0 as u8,
            stage: "priority".into(),
            instruction: "Choose an explicit legal offer to commit one decision.".into(),
            source: RequiredNullable(None),
            targets: Vec::new(),
            reserved_sacrifice: RequiredNullable(None),
            mana_cost: RequiredNullable(None),
            mana_progress: None,
            life_cost: None,
            chosen_mode: RequiredNullable(None),
            recent_facts: Vec::new(),
            announcing: None,
            paid: Vec::new(),
            copy_order: Vec::new(),
            retarget: None,
        };
        if let Some(opening) = self.state.opening() {
            let (stage, instruction) = opening.instruction();
            view.stage = stage.into();
            view.instruction = if viewer == actor {
                instruction.into()
            } else {
                format!("Waiting for Seat {}.", actor.0 + 1)
            };
            return Ok(Some(view));
        }
        if actor != viewer {
            view.stage = format!("{:?}", space.kind).to_lowercase();
            view.instruction = format!(
                "Waiting for Seat {}. Private continuation details are available only to that player.",
                actor.0 + 1
            );
            return Ok(Some(view));
        }
        let miracle = self.pending_miracle_cost();
        view.pending = self.pending_lines(viewer)?;
        // A mana ability being paid for names itself and its own cost (CR
        // 605.3a); the spell or ability it pays toward waits underneath.
        let mana_activation = holder
            .suspended
            .iter()
            .rev()
            .find(|suspended| suspended.kind == DecisionKind::ManaUpfront);
        // CR 702.94a: a miracle reveal happens as its card is drawn, inside
        // whatever is drawing it, so the drawn card is the innermost frame.
        let program = if mana_activation.is_some() {
            None
        } else {
            miracle
                .and_then(|_| {
                    holder
                        .programs
                        .iter()
                        .rfind(|p| p.holder == ProgramHolder::Resolution)
                })
                .or_else(|| {
                    [
                        ProgramHolder::PlacingTrigger,
                        ProgramHolder::Announcement,
                        ProgramHolder::Resolution,
                    ]
                    .into_iter()
                    .find_map(|kind| holder.programs.iter().find(|p| p.holder == kind))
                })
        };
        let live = |reference: VisibleReference| {
            let display_id = reference.object? as u32;
            self.state.latest_objects().find_map(|(object, _)| {
                self.decision_object(object)
                    .filter(|view| view.display_id == display_id)
                    .map(|view| (object, view))
            })
        };
        let object = |reference: VisibleReference| {
            if let Some(player) = reference.player {
                return Some(self.decision_player(PlayerId(player)));
            }
            let id = reference.object? as u32;
            self.state
                .stack_objects
                .iter()
                .find(|entry| entry.id().0 == id)
                .map(|entry| self.decision_stack_entry(entry))
                .or_else(|| live(reference).map(|(_, view)| view))
        };
        let source = mana_activation
            .map(|activation| activation.source)
            .or_else(|| program.map(|program| program.source));
        if let Some(reference) = source {
            let profile = program.map_or(0, |program| program.spell_profile);
            view.source = RequiredNullable(
                live(reference)
                    .map(|(source, mut view)| {
                        // An announced inset spell is named for itself, not its
                        // card: on the stack it already shows that face (CR
                        // 601.2a); a card still being offered names it by profile.
                        let shown = if self.spell_on_stack(source).is_some() {
                            self.state[source].front_or_inset(SpellProfile::Front)
                        } else {
                            self.state[source]
                                .spell_profiles()
                                .find(|candidate| {
                                    !candidate.is_front()
                                        && spell_profile_code(*candidate) == profile
                                })
                                .and_then(|profile| {
                                    crate::cards::content_pack::default_content_pack()
                                        .spell_definition(&self.state[source], profile)
                                })
                        };
                        if let Some(spell) = shown {
                            view.label = spell.name.clone();
                        }
                        view
                    })
                    .or_else(|| object(reference)),
            );
        }
        view.chosen_mode = RequiredNullable(
            mana_activation
                .and_then(|activation| activation.count)
                .or_else(|| program.and_then(|p| p.picks_owed.or(p.mode)))
                .map(|mode| mode as u32),
        );
        if let Some(program) = program {
            view.targets = program
                .targets
                .iter()
                .filter_map(|target| {
                    object(target.reference).map(|object| DecisionTargetView {
                        object,
                        clause: target.clause as u32,
                    })
                })
                .collect();
            view.reserved_sacrifice = RequiredNullable(program.sacrifice.and_then(object));
            if program.holder == ProgramHolder::Announcement {
                // Several chosen modes have no single index to show.
                if program.ability.is_none() && program.chosen_modes.len() > 1 {
                    if let Some((spell, _)) = live(program.source) {
                        let effects =
                            self.state[spell].spell_effects_for_modes(&program.chosen_modes);
                        if !effects.is_empty() {
                            view.pending
                                .push(format!("Chosen modes: {}", effects_description(&effects)));
                        }
                    }
                }
                if view.source.0.is_some() {
                    view.announcing = Some(
                        if program.ability.is_some() {
                            "activated_ability"
                        } else {
                            "spell"
                        }
                        .into(),
                    );
                }
            }
        }
        // A nested fee or spend has its own cost and payer.
        let announced = program.and_then(|program| program.mana.as_ref());
        let payment = holder
            .payment()
            .and_then(|owed| Some((owed.player, owed.cost.as_ref()?)))
            .or_else(|| announced.and_then(|mana| Some((mana.payer?, &mana.cost))));
        if let Some((payer, cost)) = payment {
            let remaining = self.unfunded_mana(payer, cost);
            let pool = self.state.players[payer.0].mana_pool.mana();
            let mut floating = [0_u32; 7];
            for amounts in
                std::iter::once(&pool.mana).chain(pool.classes().iter().map(|(_, amounts)| amounts))
            {
                for (total, &count) in floating.iter_mut().zip(amounts) {
                    *total += u32::from(count);
                }
            }
            let hybrid: Vec<[u8; 2]> = remaining
                .hybrid
                .iter()
                .map(|pair| pair.map(|color| color as u8))
                .collect();
            view.mana_progress = Some(ManaProgressView {
                remaining: mana_symbols(
                    remaining.cost.map(u32::from),
                    &hybrid,
                    remaining.phyrexian,
                    remaining.phyrexian_any,
                ),
                floating: mana_symbols(floating, &[], [0; 5], 0),
            });
        }
        view.mana_cost = RequiredNullable(
            payment
                .map(|(_, cost)| cost)
                .or_else(|| announced.map(|mana| &mana.cost))
                .map(cost_symbols),
        );
        // Chosen objects and actually spent mana, in receipt order. Floating
        // mana is not part of this receipt.
        let visible = self.visible_objects(viewer);
        view.paid = self
            .pending_receipt()
            .iter()
            .flat_map(PaymentReceipt::in_order)
            .map(|paid| match paid {
                PaidWith::Object(paid) => PaidView {
                    phrase: contribution_phrase(&visible, paid),
                    object: self.paid_object(paid.object, viewer),
                },
                PaidWith::Mana(unit) => PaidView {
                    phrase: spent_mana_phrase(&visible, unit),
                    object: unit
                        .source
                        .and_then(|origin| self.paid_object(origin.object, viewer)),
                },
            })
            .collect();
        if let Some((_, _, CostComponent::TapPower { selected, .. })) =
            self.paying().filter(|_| mana_activation.is_none())
        {
            view.paid.extend(selected.iter().filter_map(|&selected| {
                let object = self.paid_object(selected, viewer)?;
                let duplicate = [PlayerId(0), PlayerId(1)]
                    .into_iter()
                    .flat_map(|player| self.iter_battlefield_permanents(player))
                    .filter_map(|permanent| self.permanent_object(permanent))
                    .any(|other| {
                        other != selected && self.observed_object_name(other) == object.label
                    });
                let label = if duplicate {
                    format!("{} · #{}", object.label, object.display_id)
                } else {
                    object.label.clone()
                };
                Some(PaidView {
                    phrase: format!("{label} will tap when you finish"),
                    object: Some(object),
                })
            }));
        }
        // The optional cost choice is named for what the card
        // offers: `CastCostChoice` asks bargain and alternative costs too.
        let cast_option = match &self.pending_choice {
            Some(PendingChoice::CastCostChoice { object, cast, step, .. }) => self.describe_cast_cost(*object, *cast, *step, |prompt| match prompt {
                Some(CastCostPrompt::Alternative(cost @ AlternativeCost::Pay { .. })) if cost.exile_from_hand().is_some() => match cost.life() {
                    0 => "Choose whether to exile a card from hand rather than pay the mana cost: paying the cost uses the alternative.".into(),
                    life => format!("Choose whether to pay {life} life and exile a card from hand rather than pay the mana cost."),
                },
                Some(CastCostPrompt::Alternative(cost @ AlternativeCost::Pay { .. })) => format!("Choose whether to pay {} rather than the mana cost.", cost_description(&cost.mana())),
                Some(CastCostPrompt::Alternative(AlternativeCost::WebSlinging(cost))) => format!("Choose whether to web-sling: pay {} and return a tapped creature you control to its owner's hand rather than pay the mana cost.", cost_description(cost)),
                Some(CastCostPrompt::Alternative(AlternativeCost::Evoke(cost))) => format!("Choose whether to evoke: pay {} rather than the mana cost; the permanent is sacrificed when it enters.", cost_description(cost)),
                Some(CastCostPrompt::Alternative(AlternativeCost::Dash(cost))) => format!("Choose whether to dash: pay {} rather than the mana cost; the creature has haste and returns to its owner's hand at the next end step.", cost_description(cost)),
                Some(CastCostPrompt::Alternative(AlternativeCost::Sneak(cost))) => format!("Choose whether to cast with sneak, paying {} and returning an unblocked attacker you control to its owner's hand.", cost_description(cost)),
                Some(CastCostPrompt::Alternative(
                    AlternativeCost::Cleave(_) | AlternativeCost::Overload(_),
                ))
                | None => String::new(),
                Some(CastCostPrompt::Casualty(instance)) => format!("Choose whether to pay casualty {} from {}: sacrifice a creature with power {} or greater to copy this spell.", instance.power, self.observed_object_name(instance.source), instance.power),
                Some(CastCostPrompt::Conspire) => "Choose whether to conspire: tap two untapped creatures you control that share a color with this spell. If you do, it is copied.".into(),
                Some(CastCostPrompt::Additional(AdditionalCost::FlashSurcharge(cost))) => format!("Choose whether to {} to cast as though it had flash.", flash_surcharge_description(cost)),
                Some(CastCostPrompt::Additional(AdditionalCost::Bargain)) => "Choose whether to bargain: sacrifice an artifact, enchantment or token as you cast this spell.".into(),
                Some(CastCostPrompt::Additional(AdditionalCost::Gift(gift))) => format!("Choose whether to promise an opponent a gift ({}) as you cast this spell. They get it before the spell's other effects.", gift.name()),
                Some(CastCostPrompt::Additional(AdditionalCost::Optional(crate::state::ability::PaymentCost::TapPower { power, toward: Toward::Teamwork }))) => format!("Choose whether to cast using teamwork: tap any number of untapped creatures you control with total power {power} or more."),
                Some(CastCostPrompt::Additional(AdditionalCost::Optional(crate::state::ability::PaymentCost::BeholdChosenType { count, .. }))) => format!("Choose whether to choose a creature type and behold {count} creatures of that type as you cast this spell."),
                Some(CastCostPrompt::Additional(AdditionalCost::Kicker(_))) => "Choose whether to pay the kicker cost.".into(),
                Some(CastCostPrompt::Additional(AdditionalCost::Optional(_))) => "Choose whether to pay the optional additional cost as you cast this spell.".into(),
                Some(CastCostPrompt::Additional(AdditionalCost::Pay(_) | AdditionalCost::Replicate(_))) => String::new(),
            }),
            _ => String::new(),
        };
        let discard_instruction;
        let reservation_instruction;
        let (stage, instruction) = match &self.pending_choice {
            Some(PendingChoice::Pay { payment, .. }) => match &payment.owed[0] {
                CostComponent::Mana { help, .. } if *help != Help::default() => (
                    "payment",
                    "Produce mana, pay part of the cost another way, or finish the announced payment. Produced mana stays in the pool until spending. Unusable and surplus mana remain floating. A chosen sacrifice leaves when the payment completes; activated mana abilities commit their own costs immediately. A creature tapped for convoke pays {1} or one mana of its color; an artifact tapped for improvise, a creature or artifact tapped for waterbend, or a graveyard card exiled for delve pays {1}. Each such payment commits immediately. The payment ends once no mana is owed.",
                ),
                CostComponent::Mana { .. } => (
                    "payment",
                    "Produce mana or finish the announced payment. Produced mana stays in the pool until spending. Unusable and surplus mana remain floating. A chosen sacrifice leaves when the payment completes; activated mana abilities commit their own costs immediately. The payment ends once no mana is owed.",
                ),
                CostComponent::Behold { exile: false, .. } => (
                    "additional_cost",
                    "Choose a permanent you control or reveal an eligible card from your hand.",
                ),
                CostComponent::Behold { exile: true, .. } => (
                    "additional_cost",
                    "Choose a permanent you control or an eligible card in your hand to exile as a cost.",
                ),
                CostComponent::DiscardAtRandom => (
                    "additional_cost",
                    "Pay to discard a card chosen at random.",
                ),
                CostComponent::DiscardHand => ("additional_cost", "Pay to discard your hand."),
                CostComponent::Choose(_) => (
                    "additional_cost",
                    "Choose an object this cost names. Nothing happens to it.",
                ),
                CostComponent::Unattach(_) => (
                    "additional_cost",
                    "Choose a permanent attached to this to unattach as a cost.",
                ),
                CostComponent::Blight(count) => (
                    "additional_cost",
                    if *count == 1 {
                        "Choose a creature you control to put a -1/-1 counter on as a cost."
                    } else {
                        "Choose a creature you control to put all the -1/-1 counters on as a cost."
                    },
                ),
                CostComponent::Exile { .. } => {
                    ("additional_cost", "Choose a card to exile as a cost.")
                }
                CostComponent::BeholdChosenType { .. } => (
                    "additional_cost",
                    "Choose a creature type to behold. Many types are offered in groups first.",
                ),
                CostComponent::AnyOf(_) => ("additional_cost", "Choose how to pay the cost."),
                CostComponent::ExileFromHand(_) => (
                    "additional_cost",
                    "Choose a card in hand to exile instead of paying the spell's mana cost.",
                ),
                CostComponent::Discard if payment.operation.spell().is_some() => (
                    "additional_cost",
                    "Choose another card in hand to discard as an additional cost to cast this spell.",
                ),
                CostComponent::Discard => (
                    "additional_cost",
                    "Choose a card to discard as an activation cost.",
                ),
                CostComponent::DiscardMatching(predicate) => {
                    discard_instruction = format!(
                        "Choose a {} to discard as an activation cost.",
                        predicate_description(predicate, "card"),
                    );
                    ("additional_cost", discard_instruction.as_str())
                }
                CostComponent::Tap(_, Toward::Station) => (
                    "additional_cost",
                    "Choose another untapped creature to tap to station. The ability puts charge counters equal to that creature's power on its source as it resolves.",
                ),
                CostComponent::Tap(..) => (
                    "additional_cost",
                    "Choose an untapped permanent to tap as an activation cost.",
                ),
                CostComponent::Sacrifice(..) | CostComponent::ReturnToHand(..) => {
                    let verb = if matches!(payment.owed[0], CostComponent::Sacrifice(..)) {
                        "sacrifice"
                    } else {
                        "return to its owner's hand"
                    };
                    let balance = payment
                        .reserved_remaining()
                        .map_or_else(String::new, |(_, count)| {
                            format!(" {count} still owed, including this one.")
                        });
                    reservation_instruction = format!(
                        "Choose a permanent to {verb}.{balance} Each selection is reserved until the announced payment completes."
                    );
                    ("additional_cost", reservation_instruction.as_str())
                }
                CostComponent::Reveal(_) => (
                    "additional_cost",
                    "Choose a matching card from your hand to reveal.",
                ),
                CostComponent::Forage { .. } => (
                    "additional_cost",
                    "To forage, sacrifice a Food, which is reserved until the announced payment completes, or exile three cards from your graveyard one at a time; the first card chosen commits to exiling three. Chosen cards are reserved and exiled together as the payment completes.",
                ),
                CostComponent::ExileFromGraveyard { .. } => (
                    "additional_cost",
                    "Choose a card in your graveyard to exile as an activation cost. Chosen cards are reserved and exiled together, in one event, as the payment completes.",
                ),
                CostComponent::ExileFromGraveyardSymbols { .. } => (
                    "additional_cost",
                    "Choose cards in your graveyard to exile as an activation cost, one at a time. Once the chosen cards hold the required mana symbols you may finish paying or choose more. Chosen cards are reserved and exiled together, in one event, as the payment completes.",
                ),
                CostComponent::RemoveCounters {
                    choosing_from: None,
                    ..
                } => (
                    "additional_cost",
                    "Choose a permanent to remove one of the stated counters from. Each removal commits immediately; the cost completes once the stated number of counters are removed from among the eligible permanents.",
                ),
                CostComponent::RemoveCounters { .. } => (
                    "additional_cost",
                    "Choose which kind of counter to remove from the chosen permanent. Each mode is one counter kind on it.",
                ),
                CostComponent::TapPays { .. } => (
                    "payment",
                    "Choose what the permanent just tapped pays: an owed color or {1} by convoke, {1} by improvise, or {1} of the waterbend cost. Each mode names the same payment in every decision; only payable ones are offered.",
                ),
                CostComponent::Life(_)
                | CostComponent::LifeForMana(_)
                | CostComponent::RemoveSourceCounters(..)
                | CostComponent::AddCounters(..)
                | CostComponent::GetCounters(..)
                | CostComponent::Loyalty(_)
                | CostComponent::Source(_)
                | CostComponent::ExileGrantor(_)
                | CostComponent::TapGrantor(_) => {
                    unreachable!("paid as the payment completes, after its mana")
                }
                CostComponent::TapPower {
                    toward: Toward::Saddle,
                    ..
                } => (
                    "additional_cost",
                    "Choose creatures to saddle. When their total power is enough, you can finish or choose more. They tap together when you finish.",
                ),
                CostComponent::TapPower {
                    toward: Toward::Teamwork,
                    ..
                } => (
                    "additional_cost",
                    "Choose creatures to tap for teamwork. When their total power is enough, you can finish or choose more. They tap together when you finish.",
                ),
                CostComponent::TapPower { .. } => (
                    "additional_cost",
                    "Choose creatures to crew. When their total power is enough, you can finish or choose more. They tap together when you finish.",
                ),
            },
            Some(PendingChoice::ChooseTargets { .. } | PendingChoice::ActivatedTarget(_)) => (
                "targets",
                "Choose a target for the current clause. Previously selected targets remain bound to their clauses.",
            ),
            Some(PendingChoice::DivideAmount { .. }) => (
                "divide",
                "Assign this target's share; each target receives at least 1, and the last target receives the remainder.",
            ),
            Some(
                PendingChoice::AnnounceHybrid { .. } | PendingChoice::ActivationHybrid { .. },
            ) => ("mode", "Choose how to pay the hybrid mana symbol."),
            Some(PendingChoice::SpellMode { .. }) => ("mode", "Choose a spell mode."),
            Some(PendingChoice::ActivationUnattach { .. }) => (
                "announcement",
                "Choose the Equipment to unattach as the cost. Its mana value is the amount to divide among the targets.",
            ),
            Some(PendingChoice::ActivationX { .. }) => (
                "announcement",
                "Choose the value of X. Each choice is a value the announced total cost can pay.",
            ),
            Some(PendingChoice::FreeCastChoice { .. }) => (
                "additional_cost",
                "Choose whether to cast this spell without paying its mana cost. Decline to continue with the other available costs.",
            ),
            Some(PendingChoice::CastCostChoice { .. }) => ("additional_cost", cast_option.as_str()),
            Some(PendingChoice::AdditionalCost { .. }) => {
                ("additional_cost", "Choose how to pay the additional cost.")
            }
            Some(PendingChoice::HarmonizeTap { .. }) => (
                "additional_cost",
                "Choose a creature to tap for harmonize, or decline. The cost is reduced by generic mana equal to its power.",
            ),
            Some(PendingChoice::AnnounceX {
                object: object_id,
                cast,
                ..
            }) if cast.spell(&self.state[*object_id]).replicate().is_some() => (
                "mode",
                "Announce how many times to pay the replicate cost; each offer's mode index is that count, and the spell is copied once per payment.",
            ),
            Some(PendingChoice::AnnounceX { .. }) => (
                "mode",
                "Announce the value of X; each offer's mode index is that value.",
            ),
            None => match space.kind {
                crate::agent::action::ActionSpaceKind::DeclareAttacker => (
                    "declare_attackers",
                    "Choose each attack declaration, including the legal nonparticipation offers. Submitted declarations are committed.",
                ),
                crate::agent::action::ActionSpaceKind::DeclareBlocker => (
                    "declare_blockers",
                    "Choose each block declaration, including the legal nonparticipation offers. Submitted declarations are committed.",
                ),
                _ => (
                    "priority",
                    "Choose an explicit legal offer to commit one decision.",
                ),
            },
        };
        view.stage = stage.into();
        view.instruction = instruction.into();
        if let Some(suspended) = &self.state.suspended_decision {
            let name_instruction;
            let (stage, instruction) = match &suspended.decision {
                Decision::EnterAttacking { .. } => (
                    "resolution_choice",
                    "Choose who or what the entering creature attacks.",
                ),
                Decision::OrderEntryChoices { .. } => (
                    "order_entry_choices",
                    "Choose the entering permanent whose choice you want to make next.",
                ),
                Decision::Behold(_) => (
                    "behold",
                    "Choose a permanent you control or reveal an eligible card from your hand. Decline when offered.",
                ),
                Decision::Proliferate { .. } => (
                    "proliferate",
                    "Choose permanents or players with counters, then finish to add one of each kind they already have.",
                ),
                Decision::ChooseEntryValue { question, .. } if question.object.is_none() => {
                    ("resolution_choice", "Choose a value for this effect.")
                }
                Decision::ChooseEntryValue { .. } => {
                    ("entry_choice", "Choose for the entering permanent.")
                }
                Decision::AttachOnEntry { .. } => (
                    "attach_on_entry",
                    "Choose what the Aura enters attached to.",
                ),
                Decision::EachPlayerMay { .. } => (
                    "each_player_may",
                    "Choose whether to take the optional effect.",
                ),
                Decision::EnterAsCopy { .. } => (
                    "resolution_choice",
                    "Choose a permanent or graveyard card to copy, or decline this copy replacement.",
                ),
                Decision::ManaUpfront {
                    sacrifice_remaining,
                    tap_remaining: 0,
                    ..
                } if *sacrifice_remaining > 0 => (
                    "additional_cost",
                    "Choose a permanent to sacrifice to pay the mana ability's cost. Each selection is reserved and sacrificed with the other costs; the continuation records the unpaid count.",
                ),
                Decision::ManaUpfront { tap_remaining, .. } if *tap_remaining > 0 => (
                    "tap_payment",
                    "Choose an untapped permanent to pay the ability's tap cost. Each selected tap is reserved until the mana ability pays its costs.",
                ),
                Decision::ManaUpfront { .. } => (
                    "mana_payment",
                    "Pay the mana ability activation cost before choosing its output.",
                ),
                Decision::ManaChoice {
                    production: crate::flow::decision::ManaProduction::Bonus { .. },
                    ..
                } => (
                    "mana_color",
                    "Choose the type of mana the source's triggered mana ability adds, one of the types the tapped permanent's mana ability produced. The tapping player chooses; the produced mana is already in the pool and this does not open priority.",
                ),
                Decision::ManaSpend { .. } => (
                    "mana_spend",
                    "Choose one unit of mana to spend. Its color, restriction, spend effect and expiry are retained. Each offered choice can complete every saved payment; spent units cannot be undone.",
                ),
                Decision::ManaChoice { .. } => (
                    "mana_color",
                    "Choose the mana to add. The mana ability's activation costs have already committed; this does not open priority.",
                ),
                Decision::ChooseObject { .. } => (
                    "resolution_choice",
                    "Choose an eligible permanent for the resolving instruction (sacrifice, tap, ...), not as an announcement cost.",
                ),
                Decision::Learn { .. } => (
                    "learn",
                    "Take a Lesson, discard and draw, or decline Learn. Navigation does not commit a choice.",
                ),
                Decision::Scry { .. } => ("scry", "Choose the placement of the inspected cards."),
                Decision::OrderLibrary { end, .. } => match OrderedEnd::from(*end) {
                    OrderedEnd::Bottom => (
                        "order_library_bottom",
                        "Choose which remaining card to draw first among these cards. The whole order goes on the bottom after the final choice.",
                    ),
                    OrderedEnd::Top => (
                        "order_library_top",
                        "Choose which remaining card to draw next. Earlier choices stay above later choices; the last card is placed automatically.",
                    ),
                },
                Decision::OrderSpellCopies {
                    recipients, next, ..
                } => {
                    view.copy_order = recipients[..*next]
                        .iter()
                        .filter_map(|&recipient| {
                            self.visible_reference(recipient, viewer).object?;
                            self.decision_object(recipient)
                        })
                        .collect();
                    (
                        "order_spell_copies",
                        "Choose which remaining target's copy should resolve next. All copies go on the stack when the order is complete.",
                    )
                }
                Decision::ManifestDread { .. } => (
                    "manifest_dread",
                    "Choose a card to manifest. Put the other into your graveyard.",
                ),
                Decision::Surveil { .. } => (
                    "surveil",
                    "Choose inspected cards to put into your graveyard, then keep and order the rest on top.",
                ),
                Decision::ChooseConniver { .. } => (
                    "choose_conniver",
                    "Choose which of your permanents connives next.",
                ),
                Decision::OrderMeldedCards { .. } => (
                    "order_melded_cards",
                    "Choose the relative order of the two cards leaving the battlefield.",
                ),
                Decision::AssignCombatDamage { .. } => (
                    "assign_combat_damage",
                    "Assign combat damage from the attacker.",
                ),
                Decision::OrderReplacement { .. }
                    if space.actions.iter().any(|action| {
                        matches!(action, crate::agent::action::Action::Decline { .. })
                    }) =>
                {
                    (
                        "order_replacement",
                        "Choose the next replacement to apply to the proposed event, or decline the optional one.",
                    )
                }
                Decision::OrderReplacement { .. } => (
                    "order_replacement",
                    "Choose the next replacement to apply to the proposed event.",
                ),
                Decision::ChoosePaymentX { .. } => (
                    "resolution_payment",
                    "Choose X for the optional payment, or decline. Targets are chosen only after payment.",
                ),
                Decision::SearchNamed { name: None, .. } => (
                    "private_search",
                    "Inspect the searched zones, then stop and shuffle. There is no chosen name to match.",
                ),
                Decision::SearchNamed {
                    owner,
                    name,
                    remaining,
                    any_number,
                    ..
                } if !self.can_stop_named_search(
                    *owner,
                    name.as_deref(),
                    *remaining,
                    *any_number,
                ) =>
                {
                    (
                        "private_search",
                        "Choose a matching card to exile. You must exile all graveyard matches before you can stop and shuffle.",
                    )
                }
                Decision::SearchNamed { .. } => (
                    "private_search",
                    "Inspect the searched zones. Choose a matching card to exile, or stop and shuffle.",
                ),
                Decision::Payment(progress)
                    if matches!(progress.owed.first(), Some(CostComponent::Discard)) =>
                {
                    (
                        "resolution_payment",
                        "Choose a card from your hand to discard, or decline.",
                    )
                }
                Decision::Payment(progress)
                    if matches!(progress.owed.first(), Some(CostComponent::GetCounters(..))) =>
                {
                    (
                        "resolution_payment",
                        "Get the stated counters for the resolving effect, or decline. The counters are put on you at once.",
                    )
                }
                Decision::Payment(_) => (
                    "resolution_payment",
                    "Choose a legal payment for the resolving effect, or decline when offered. Submitted costs remain committed.",
                ),
                Decision::NameCard { scope, .. } if !scope.filter.is_any() => {
                    let (article, noun) = scope.filter.qualifier().expect("a narrowed filter");
                    name_instruction = if scope.is_leaf() {
                        format!("Choose {article} {noun} card name.")
                    } else {
                        format!("Choose the group containing the {noun} card name you want. Choosing a group only narrows the prompt.")
                    };
                    ("name_card", name_instruction.as_str())
                }
                Decision::NameCard { scope, .. } if !scope.is_leaf() => (
                    "name_card",
                    "Choose the group of names containing the card name you want. Choosing a group names nothing and commits nothing; the next choice offers the group's names or smaller groups.",
                ),
                Decision::NameCard { .. } => (
                    "name_card",
                    "Choose a card name from this group of the installed naming vocabulary.",
                ),
                Decision::ChooseOption { options, .. } => match options.as_slice() {
                    [take, decline] if !take.is_empty() && decline.is_empty() => (
                        "optional_effect",
                        "Choose whether to take the optional effect.",
                    ),
                    _ => ("resolution_mode", "Choose a mode for the resolving effect."),
                },
                Decision::Discard { .. } => (
                    "discard",
                    "Choose a card to discard, or decline when offered.",
                ),
                Decision::SelectObjects { .. }
                    if suspended.decision.library_look()
                        == Some(crate::flow::decision::LibraryLook::Private) =>
                {
                    (
                        "private_inspection",
                        "Choose from the library cards you looked at, or decline. Only you have seen them; a later instruction says whether a chosen card is revealed.",
                    )
                }
                Decision::SelectObjects { .. }
                    if suspended.decision.library_look()
                        == Some(crate::flow::decision::LibraryLook::Revealed) =>
                {
                    (
                        "select_cards",
                        "Choose from the library cards revealed to every player, or decline when offered. The resolving effect says where the chosen cards and the rest go.",
                    )
                }
                Decision::SelectObjects { walk: Some(_), .. } => (
                    "each_player_chooses",
                    "Choose from the eligible objects for yourself. Each player chooses in turn, then the resolving effect acts on every player's choices together.",
                ),
                Decision::SelectObjects {
                    origin: crate::flow::decision::SelectionOrigin::Library,
                    ..
                } => (
                    "private_search",
                    "Inspect the permitted library candidates. Choose a card, then finish searching when offered.",
                ),
                Decision::SelectObjects {
                    origin:
                        crate::flow::decision::SelectionOrigin::AsEnters(
                            crate::state::payment::How::Sacrificed,
                        ),
                    ..
                } => (
                    "as_enters_sacrifice",
                    "Choose permanents to sacrifice as this enters, then finish selection.",
                ),
                Decision::SelectObjects {
                    origin: crate::flow::decision::SelectionOrigin::AsEnters(_),
                    ..
                } => (
                    "as_enters_exile",
                    "Choose cards to exile as this enters, then finish selection.",
                ),
                Decision::SelectObjects { .. } => (
                    "select_cards",
                    "Choose from the eligible cards, then finish selection when offered.",
                ),
                Decision::LegendRule { .. } => {
                    ("legend_rule", "Choose which legendary permanent to keep.")
                }
                Decision::DiscardFromRevealedHand { optional: true, .. } => (
                    "revealed_hand",
                    "You may choose a card from the revealed hand for its owner to discard, or decline.",
                ),
                Decision::DiscardFromRevealedHand { .. } => (
                    "revealed_hand",
                    "Choose a card from the revealed hand for its owner to discard.",
                ),
                Decision::CastDuringResolution { offer, .. }
                    if offer.cost == PlayCost::WithoutPayingManaCost =>
                (
                    "free_cast",
                    "Choose a spell to cast without paying its mana cost, or decline.",
                ),
                Decision::CastDuringResolution { .. } => (
                    "resolution_cast",
                    "Choose a spell to cast now, paying its costs, or decline.",
                ),
                Decision::DistributeCounters { .. } => (
                    "distribute_counters",
                    "Place the next counter on a tapped creature an opponent controls; each placement is one choice.",
                ),
                Decision::Retarget { object, chosen, .. } => {
                    let keep = space.actions.iter().any(|action| {
                        matches!(action, crate::agent::action::Action::Decline { .. })
                    });
                    view.retarget = Some(RetargetView {
                        subject: self.retarget_subject(object, viewer),
                        chosen: chosen
                            .iter()
                            .map(|target| self.decision_target(*target, viewer))
                            .collect(),
                        keep: keep.then(|| KeepTargetView {
                            target: RequiredNullable(
                                self.inherited_target(object, chosen.len())
                                    .and_then(|target| self.decision_target(target, viewer)),
                            ),
                        }),
                    });
                    let instruction = match object {
                        Retargeted::Copy(_) => {
                            "Choose new targets for the copy, or keep its targets when offered. The copy goes on the stack after you finish."
                        }
                        Retargeted::Stack(_) => {
                            "Choose a new target for the spell or ability on the stack, or keep its target when offered."
                        }
                    };
                    ("retarget", instruction)
                }
                Decision::ExileLinked { .. } => (
                    "linked_exile",
                    "Choose a card to exile; the resolving ability's controller may later cast it as that ability allows.",
                ),
                Decision::PartitionPiles { public: true, .. } => (
                    "partition_piles",
                    "Put the indicated card into one of the two revealed piles. The library's owner chooses which pile to put into their hand.",
                ),
                Decision::PartitionPiles { .. } => (
                    "partition_piles",
                    "Put the indicated card into the face-up or face-down pile. Your opponent sees the face-up cards once the piles are complete.",
                ),
                Decision::ChoosePile { .. } => (
                    "choose_pile",
                    "Choose which pile its owner puts into their hand. The other pile goes to their graveyard.",
                ),
                Decision::OpponentSplitsRevealed { .. } => (
                    "choose_revealed",
                    "Choose from the cards your opponent revealed; the resolving effect says where the chosen cards and the rest go.",
                ),
            };
            view.stage = stage.into();
            view.instruction = instruction.into();
            // The reveal is not a payment: it has no cost to show, and the
            // card it names is the one just drawn.
            if let Some(cost) = miracle {
                let card = view
                    .source
                    .0
                    .as_ref()
                    .map_or("the drawn card", |source| &source.label);
                view.stage = "miracle".into();
                view.instruction = format!(
                    "Reveal {card} for miracle, or don't. If you reveal it, you may cast it for {} when the miracle ability resolves.",
                    cost_description(cost)
                );
                view.mana_cost = RequiredNullable(None);
                view.mana_progress = None;
            }
            // A payment asked outside any frame (a land's "pay 2 life" as it
            // enters) still names its price and the entering card.
            if let Decision::Payment(progress) = &suspended.decision {
                if let (None, Some(entry)) = (&view.source.0, progress.entry) {
                    view.source = RequiredNullable(self.decision_object(entry));
                }
                if let Some(crate::flow::payment::CostComponent::Life(amount)) =
                    progress.owed.first()
                {
                    let purpose = view
                        .source
                        .0
                        .as_ref()
                        .map_or("the resolving effect", |source| &source.label);
                    view.instruction = format!(
                        "Pay {amount} life for {purpose}, or decline. Paying is offered only when your life total is at least that amount, and the life is lost at once."
                    );
                    view.life_cost = Some(*amount);
                }
            }
        }
        if let Some(placement) = self
            .state
            .trigger_placement
            .as_ref()
            .filter(|_| self.pending_choice.is_none())
        {
            let choosing_mode = placement
                .placing
                .as_ref()
                .is_some_and(|trigger| self.pending_mode_rule(trigger).is_some());
            view.stage = if choosing_mode {
                "trigger_mode"
            } else if placement.placing.is_some() {
                "trigger_targets"
            } else {
                "order_triggers"
            }
            .into();
            view.instruction = if let Some(trigger) = &placement.placing {
                let Some(description) =
                    crate::agent::ability_description::pending_trigger_description(self, trigger)
                else {
                    return Ok(None);
                };
                if choosing_mode {
                    format!(
                        "{description}. Choose this ability's mode, then its targets, before placing the next one."
                    )
                } else {
                    format!(
                        "{description}. Choose targets for this ability before placing the next one. Earlier placements and paid costs remain committed."
                    )
                }
            } else {
                "Choose the next ability to put on the stack. Later placements resolve first. Each selection commits immediately.".into()
            };
        }
        if actor != player {
            view.instruction = format!(
                "Seat {} chooses for Seat {} using that player's resources. {}",
                actor.0 + 1,
                player.0 + 1,
                view.instruction
            );
        }
        Ok(Some(view))
    }
}
