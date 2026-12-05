//! Action-aligned offers and object bindings for semantic Commands.

use std::collections::{BTreeMap, BTreeSet};

use serde::{ser::SerializeStruct, Deserialize, Serialize};

use crate::{
    agent::action::{Action, ActionSpaceKind},
    cards::content_pack::default_content_pack,
    flow::{combat::AttackTarget, game::Game},
    state::{
        card::SpellProfile,
        game_object::{ObjectId, PermanentId, PlayerId, Target},
    },
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct DecisionOptionId(pub u32);

type ObjectCandidateBinding = (DecisionOptionId, u16, u32, ObjectId);

/// Private authority minted with one published engine decision.
///
/// This is not the Game protocol's match revision or prompt ID. Its only job
/// is to make a decoded command unusable after the engine publishes another
/// decision, even when that later decision has superficially identical legal
/// actions. Search forks cloned from the offered state intentionally retain
/// the same binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecisionBinding(u64);

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptKind {
    Priority,
    DeclareAttackers,
    DeclareBlockers,
    ChooseTarget,
    Scry,
    LookAndSelect,
    PayOrNot,
    Modal,
    Learn,
    Waterbend,
    Discard,
    LegendRule,
    OrderTriggers,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionVerb {
    ActivateAbility,
    Cast,
    ChooseMode,
    ChooseTrigger,
    ChooseTarget,
    DeclareAttacker,
    DeclareBlocker,
    Decline,
    PassPriority,
    PayCost,
    PlayLand,
    ScryBottom,
    ScryKeep,
    SelectCard,
    LearnTakeLesson,
    LearnDiscard,
    WaterbendTap,
    TapForMana,
}

/// Viewer-observable identity of an admitted public commitment. This is
/// intentionally narrower than `Action`: private object IDs, positional
/// indexes, and unresolved prompt structure are excluded.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PublicCommitment {
    PassPriority,
    Cast { card: String },
    PlayLand { card: String },
    Discard { card: String },
    LearnTakeLesson { card: String },
    DeclineLearn,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct DecisionOption {
    pub id: DecisionOptionId,
    pub actor: u8,
    pub verb: DecisionVerb,
    pub public_commitment: Option<PublicCommitment>,
    pub label: String,
    pub confirm_label: String,
}

impl Serialize for DecisionOption {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut offer = serializer.serialize_struct(
            "DecisionOption",
            8 + usize::from(self.public_commitment.is_some()),
        )?;
        offer.serialize_field("id", &self.id)?;
        offer.serialize_field("actor", &self.actor)?;
        offer.serialize_field("verb", &self.verb)?;
        if let Some(commitment) = &self.public_commitment {
            offer.serialize_field("public_commitment", commitment)?;
        }
        // These empty fields are frozen in decision schema version 8.
        offer.serialize_field("source", &Option::<()>::None)?;
        offer.serialize_field("label", &self.label)?;
        offer.serialize_field("help", &Option::<()>::None)?;
        offer.serialize_field("choices", &[] as &[()])?;
        offer.serialize_field("confirm_label", &self.confirm_label)?;
        offer.end()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DecisionProjection {
    pub actor: u8,
    pub kind: PromptKind,
    pub offers: Vec<DecisionOption>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DecisionSubmission {
    pub offer_id: DecisionOptionId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AtomicCommand {
    SearchAction {
        binding: DecisionBinding,
        action: Action,
    },
}

#[derive(Clone, Debug)]
enum InternalOffer {
    SearchAction { action: Action },
}

#[derive(Clone, Debug)]
pub struct DecisionSurface {
    projection: DecisionProjection,
    binding: DecisionBinding,
    internal: BTreeMap<DecisionOptionId, InternalOffer>,
}

impl DecisionSurface {
    pub fn projection(&self) -> &DecisionProjection {
        &self.projection
    }

    pub(crate) fn into_projection(self) -> DecisionProjection {
        self.projection
    }

    /// Resolve only IDs minted by this offer set.
    pub fn decode(
        &self,
        submission: &DecisionSubmission,
    ) -> Result<AtomicCommand, DecisionSurfaceError> {
        let InternalOffer::SearchAction { action } = self
            .internal
            .get(&submission.offer_id)
            .ok_or(DecisionSurfaceError::UnknownOffer(submission.offer_id))?;
        Ok(AtomicCommand::SearchAction {
            binding: self.binding,
            action: action.clone(),
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionSurfaceError {
    GameOver,
    NoActiveActionSpace,
    WrongDecision,
    MissingActor,
    IdentityOverflow,
    Invariant(String),
    UnknownOffer(DecisionOptionId),
    StaleOrIllegal(String),
}

impl std::fmt::Display for DecisionSurfaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GameOver => write!(f, "game is over"),
            Self::NoActiveActionSpace => write!(f, "no active action space"),
            Self::WrongDecision => write!(f, "current decision has no structured offer support"),
            Self::MissingActor => write!(f, "priority action space has no actor"),
            Self::IdentityOverflow => write!(f, "offer identity exceeds the wire domain"),
            Self::Invariant(message) => write!(f, "structured offer invariant failed: {message}"),
            Self::UnknownOffer(offer) => write!(f, "unknown offer {}", offer.0),
            Self::StaleOrIllegal(message) => write!(f, "stale or illegal command: {message}"),
        }
    }
}

impl std::error::Error for DecisionSurfaceError {}

impl Game {
    /// Resolve the object addresses recorded by decision schema version 8.
    /// Invalid or constrained prompts issue no bindings.
    pub(crate) fn object_candidate_bindings(&self) -> Vec<ObjectCandidateBinding> {
        self.try_object_candidate_bindings().unwrap_or_default()
    }

    fn try_object_candidate_bindings(&self) -> Option<Vec<ObjectCandidateBinding>> {
        if self.is_game_over() {
            return None;
        }
        let space = self.action_space()?;
        wire_player_id(space.player?).ok()?;
        match space.kind {
            ActionSpaceKind::Priority => self.priority_candidate_bindings(&space.actions),
            ActionSpaceKind::DeclareAttacker if !self.attacker_declaration_is_constrained() => {
                let (player, attackers) = self.current_attacker_declaration().ok()?;
                let defenders: Vec<_> = self.declaration_targets(player).collect();
                if defenders.len() <= 1 {
                    self.attacker_candidate_bindings(&attackers)
                } else {
                    self.defender_candidate_bindings(&attackers, &defenders)
                }
            }
            _ => None,
        }
    }

    fn priority_candidate_bindings(
        &self,
        actions: &[Action],
    ) -> Option<Vec<ObjectCandidateBinding>> {
        let mut bindings = Vec::new();
        let mut offers = 0;
        for action in actions {
            if matches!(action, Action::PassPriority { .. }) {
                next_offer_id(offers).ok()?;
                offers += 1;
                continue;
            }
            let Some((object, targets)) = self.priority_precondition_targets(action) else {
                continue;
            };
            let offer = next_offer_id(offers).ok()?;
            offers += 1;
            self.state.live(object)?;
            for (index, target) in self
                .deduplicate_interchangeable_targets(targets)
                .into_iter()
                .enumerate()
            {
                let candidate = u32::try_from(index).ok()?;
                match target {
                    Target::Player(player) => {
                        wire_player_id(player).ok()?;
                    }
                    Target::Permanent(permanent) => {
                        let object = self.permanent_object(permanent)?;
                        self.object_event_ref(object)?;
                        bindings.push((offer, 1, candidate, object));
                    }
                    Target::GraveyardCard(object) => {
                        self.state.live(object)?;
                    }
                    Target::StackSpell(_) | Target::StackAbility(_) => {
                        self.stack_index_of(target)?;
                    }
                }
            }
        }
        Some(bindings)
    }

    fn attacker_candidate_bindings(
        &self,
        attackers: &[PermanentId],
    ) -> Option<Vec<ObjectCandidateBinding>> {
        let (singletons, groups): (Vec<_>, Vec<_>) = self
            .partition_interchangeable_permanents(attackers)
            .into_iter()
            .partition(|class| class.len() == 1);
        u16::try_from(singletons.len()).ok()?;
        // Role 1 holds the singletons when present. Each larger class gets
        // one role whose nth candidate names the last object in its prefix.
        let mut roles: Vec<Vec<PermanentId>> = Vec::new();
        if !singletons.is_empty() {
            roles.push(singletons.into_iter().flatten().collect());
        }
        roles.extend(groups);
        let mut bindings = Vec::new();
        for (index, role) in roles.into_iter().enumerate() {
            let role_id = u16::try_from(index + 1).ok()?;
            for (index, permanent) in role.into_iter().enumerate() {
                let object = self.permanent_object(permanent)?;
                self.object_event_ref(object)?;
                bindings.push((
                    DecisionOptionId(0),
                    role_id,
                    u32::try_from(index).ok()?,
                    object,
                ));
            }
        }
        Some(bindings)
    }

    fn defender_candidate_bindings(
        &self,
        attackers: &[PermanentId],
        defenders: &[AttackTarget],
    ) -> Option<Vec<ObjectCandidateBinding>> {
        let defender_permanents = defenders
            .iter()
            .filter_map(|defender| match defender {
                AttackTarget::Permanent(object) => self.lookup_current_permanent(*object).ok(),
                AttackTarget::Player(_) => None,
            })
            .collect::<Vec<_>>();
        let classes = self.partition_interchangeable_permanents(&defender_permanents);
        let class_of = class_index(&classes);
        let mut bindings = Vec::new();
        for (index, &attacker) in attackers.iter().enumerate() {
            self.permanent_object(attacker)?;
            let role = u16::try_from(index).ok()?;
            let mut per_class = vec![0; classes.len()];
            let mut candidates = 0;
            for defender in defenders {
                match *defender {
                    AttackTarget::Player(seat) => {
                        wire_player_id(seat).ok()?;
                    }
                    AttackTarget::Permanent(object) => {
                        let permanent = self.lookup_current_permanent(object).ok()?;
                        if let Some(&class) = class_of.get(&permanent) {
                            // The nth attacker can distinguish up to n copies.
                            if per_class[class] >= index + 1 {
                                continue;
                            }
                            per_class[class] += 1;
                        }
                        self.object_event_ref(self.permanent_object(permanent)?)?;
                        bindings.push((
                            DecisionOptionId(0),
                            role,
                            u32::try_from(candidates).ok()?,
                            object,
                        ));
                    }
                }
                candidates += 1;
            }
        }
        Some(bindings)
    }

    /// Project one stable action-aligned decision option for every action in
    /// the current authoritative policy surface.
    pub fn decision_surface(&self) -> Result<DecisionSurface, DecisionSurfaceError> {
        if self.is_game_over() {
            return Err(DecisionSurfaceError::GameOver);
        }
        let action_space = self
            .action_space()
            .ok_or(DecisionSurfaceError::NoActiveActionSpace)?;
        let actor = action_space
            .player
            .ok_or(DecisionSurfaceError::MissingActor)?;
        let wire_actor = wire_player_id(actor)?;
        if action_space.actions.is_empty() {
            return Err(DecisionSurfaceError::Invariant(
                "search action space is empty".to_string(),
            ));
        }

        let mut offers = Vec::with_capacity(action_space.actions.len());
        let mut internal = BTreeMap::new();
        for action in &action_space.actions {
            let id = next_offer_id(offers.len())?;
            let label = self
                .action_description(action)
                .unwrap_or_else(|| format!("{:?}", action.action_type()));
            let public_commitment = match (action_space.kind, action) {
                (_, Action::PassPriority { .. }) => Some(PublicCommitment::PassPriority),
                (_, Action::CastSpell { object, .. } | Action::PlayLand { object, .. }) => {
                    // The chosen face's name: a modal back or an Adventure.
                    let card = default_content_pack()
                        .spell_definition(&self.state[*object], action.spell_profile())
                        .expect("offered face")
                        .name
                        .clone();
                    Some(if matches!(action, Action::PlayLand { .. }) {
                        PublicCommitment::PlayLand { card }
                    } else {
                        PublicCommitment::Cast { card }
                    })
                }
                (ActionSpaceKind::Learn, Action::LearnDiscard { object, .. })
                | (ActionSpaceKind::Discard, Action::SelectCard { object, .. }) => {
                    Some(PublicCommitment::Discard {
                        card: self.state[*object].name.clone(),
                    })
                }
                (ActionSpaceKind::Learn, Action::LearnTakeLesson { object, .. }) => {
                    Some(PublicCommitment::LearnTakeLesson {
                        card: self.state.source_base(*object).1.name.clone(),
                    })
                }
                (ActionSpaceKind::Learn, Action::Decline { .. }) => {
                    Some(PublicCommitment::DeclineLearn)
                }
                _ => None,
            };
            offers.push(DecisionOption {
                id,
                actor: wire_actor,
                verb: search_offer_verb(action),
                public_commitment,
                label: label.clone(),
                confirm_label: label,
            });
            internal.insert(
                id,
                InternalOffer::SearchAction {
                    action: action.clone(),
                },
            );
        }

        Ok(DecisionSurface {
            projection: DecisionProjection {
                actor: wire_actor,
                kind: search_prompt_kind(action_space.kind)?,
                offers,
            },
            binding: DecisionBinding(self.decision_epoch),
            internal,
        })
    }

    // Recorded Commands address these candidates by their position in the compact
    // priority projection. Keep its front-face AnyTarget ordering stable.
    fn priority_precondition_targets(&self, action: &Action) -> Option<(ObjectId, Vec<Target>)> {
        let Action::CastSpell {
            player,
            object,
            profile: SpellProfile::Front,
            ..
        } = action
        else {
            return None;
        };
        let card = &self.state[*object];
        let requirements = card.target_requirements();
        let [requirement] = requirements.as_ref() else {
            return None;
        };
        (card.optional_cost().is_none()
            && requirement.spec.is_any_target()
            && requirement.min == 1
            && requirement.max == 1)
            .then(|| {
                (
                    *object,
                    self.legal_spell_targets(*player, *object, card, requirement)
                        .collect(),
                )
            })
    }

    /// Decode IDs against one exact offer set and apply the resulting command
    /// through the existing rules path as one transactional call.
    pub fn apply_offer_submission(
        &mut self,
        offers: &DecisionSurface,
        submission: &DecisionSubmission,
    ) -> Result<bool, DecisionSurfaceError> {
        #[cfg(feature = "benchmark")]
        let decode_timer = crate::benchmark_search::Timer::new("command_validation");
        let command = offers.decode(submission)?;
        #[cfg(feature = "benchmark")]
        drop(decode_timer);
        self.apply_atomic_command(&command)
    }

    pub fn apply_atomic_command(
        &mut self,
        command: &AtomicCommand,
    ) -> Result<bool, DecisionSurfaceError> {
        let AtomicCommand::SearchAction { binding, action } = command;
        self.apply_search_action(*binding, action)
    }

    /// Commit one action-aligned search Command after every fallible check.
    ///
    /// `decision_surface` stores an exact clone of a currently legal
    /// action. Check the binding and action before taking the published decision.
    /// If that action cannot execute in the same epoch, the engine has broken
    /// its legality invariant.
    fn apply_search_action(
        &mut self,
        binding: DecisionBinding,
        action: &Action,
    ) -> Result<bool, DecisionSurfaceError> {
        #[cfg(feature = "benchmark")]
        let validation_timer = crate::benchmark_search::Timer::new("command_validation");
        if binding != DecisionBinding(self.decision_epoch) {
            return Err(DecisionSurfaceError::StaleOrIllegal(
                "offer set no longer names the current decision".to_string(),
            ));
        }
        if self.is_game_over() {
            return Err(DecisionSurfaceError::GameOver);
        }
        let space = self
            .action_space()
            .ok_or(DecisionSurfaceError::NoActiveActionSpace)?;
        let Some(index) = space.actions.iter().position(|legal| legal == action) else {
            return Err(DecisionSurfaceError::StaleOrIllegal(
                "search action is no longer offered".to_string(),
            ));
        };

        #[cfg(feature = "benchmark")]
        drop(validation_timer);
        #[cfg(feature = "benchmark")]
        let _rules_timer = crate::benchmark_search::Timer::new("rules_execution");
        let decision = self.published_decision.take().expect("validated offer");
        self.execute_published_choice(&decision.space, index)
            .unwrap_or_else(|error| {
                panic!("decision surface admitted an unexecutable action: {error}")
            });
        self.finish_published_choice(decision.space.player, index)
            .map_err(|error| DecisionSurfaceError::Invariant(error.0))
    }

    fn attacker_declaration_is_constrained(&self) -> bool {
        if self.attack_targets(self.active_player()).any(|t| match t {
            AttackTarget::Permanent(object) => self.state.permanent_of(object).is_some_and(|id| {
                self.has_restriction(
                    id,
                    crate::state::card::Restriction::CantBeAttackedByMoreThanOne,
                )
            }),
            _ => false,
        }) {
            return true;
        }
        let current = self
            .action_space()
            .into_iter()
            .flat_map(|space| &space.actions)
            .find_map(|action| match action {
                Action::DeclareAttacker { permanent, .. } => Some(*permanent),
                _ => None,
            });
        let pending = self
            .state
            .combat
            .as_ref()
            .into_iter()
            .flat_map(|combat| combat.attackers_to_declare.iter().copied());
        if current.into_iter().chain(pending.clone()).any(|attacker| {
            self.must_attack(attacker)
                || self.has_restriction(attacker, crate::state::card::Restriction::CantAttackAlone)
        }) {
            return true;
        }
        let Some(combat) = self.state.combat.as_deref() else {
            return false;
        };
        if combat.declined_attackers.is_empty() {
            return false;
        }
        let candidates: Vec<_> = current.into_iter().chain(pending).collect();
        self.any_interchangeable_permanent(&combat.declined_attackers, &candidates)
    }

    /// Recover the complete, still-undecided attacker batch from the current
    /// sequential attacker prompt. The first permanent was popped while the
    /// prompt was built; the remainder will be popped from the back.
    fn current_attacker_declaration(
        &self,
    ) -> Result<(PlayerId, Vec<PermanentId>), DecisionSurfaceError> {
        let action_space = self
            .action_space()
            .ok_or(DecisionSurfaceError::NoActiveActionSpace)?;
        if action_space.kind != ActionSpaceKind::DeclareAttacker {
            return Err(DecisionSurfaceError::WrongDecision);
        }
        let subject = action_space
            .actions
            .first()
            .map(|action| action.player())
            .ok_or(DecisionSurfaceError::MissingActor)?;

        let mut current = None;
        let mut attacks = BTreeSet::new();
        for action in &action_space.actions {
            let Action::DeclareAttacker {
                player,
                permanent,
                attack,
            } = action
            else {
                return Err(DecisionSurfaceError::Invariant(
                    "declare-attacker prompt contains another action kind".to_string(),
                ));
            };
            if *player != subject {
                return Err(DecisionSurfaceError::Invariant(
                    "declare-attacker prompt contains another rules player".to_string(),
                ));
            }
            if current
                .replace(*permanent)
                .is_some_and(|seen| seen != *permanent)
            {
                return Err(DecisionSurfaceError::Invariant(
                    "declare-attacker prompt names multiple permanents".to_string(),
                ));
            }
            attacks.insert(attack.is_some());
        }
        let current = current.ok_or_else(|| {
            DecisionSurfaceError::Invariant("declare-attacker prompt is empty".to_string())
        })?;
        if attacks != BTreeSet::from([false, true]) {
            return Err(DecisionSurfaceError::Invariant(
                "declare-attacker prompt must offer attack and decline".to_string(),
            ));
        }

        let combat = self.state.combat.as_ref().ok_or_else(|| {
            DecisionSurfaceError::Invariant(
                "declare-attacker prompt has no combat state".to_string(),
            )
        })?;
        let mut declaration_order = Vec::with_capacity(combat.attackers_to_declare.len() + 1);
        declaration_order.push(current);
        declaration_order.extend(combat.attackers_to_declare.iter().rev().copied());
        if declaration_order
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            != declaration_order.len()
        {
            return Err(DecisionSurfaceError::Invariant(
                "declare-attacker prompt repeats a permanent".to_string(),
            ));
        }
        Ok((subject, declaration_order))
    }
}

fn class_index(classes: &[Vec<PermanentId>]) -> BTreeMap<PermanentId, usize> {
    let mut map = BTreeMap::new();
    for (class_idx, class) in classes.iter().enumerate() {
        for &perm in class {
            map.insert(perm, class_idx);
        }
    }
    map
}

fn wire_player_id(player: PlayerId) -> Result<u8, DecisionSurfaceError> {
    u8::try_from(player.0).map_err(|_| DecisionSurfaceError::IdentityOverflow)
}

fn next_offer_id(len: usize) -> Result<DecisionOptionId, DecisionSurfaceError> {
    u32::try_from(len)
        .map(DecisionOptionId)
        .map_err(|_| DecisionSurfaceError::IdentityOverflow)
}

fn search_prompt_kind(kind: ActionSpaceKind) -> Result<PromptKind, DecisionSurfaceError> {
    match kind {
        ActionSpaceKind::Priority => Ok(PromptKind::Priority),
        ActionSpaceKind::DeclareAttacker => Ok(PromptKind::DeclareAttackers),
        ActionSpaceKind::DeclareBlocker => Ok(PromptKind::DeclareBlockers),
        ActionSpaceKind::ChooseTarget => Ok(PromptKind::ChooseTarget),
        ActionSpaceKind::Scry => Ok(PromptKind::Scry),
        ActionSpaceKind::LookAndSelect => Ok(PromptKind::LookAndSelect),
        ActionSpaceKind::PayOrNot => Ok(PromptKind::PayOrNot),
        ActionSpaceKind::Modal => Ok(PromptKind::Modal),
        ActionSpaceKind::Learn => Ok(PromptKind::Learn),
        ActionSpaceKind::Waterbend => Ok(PromptKind::Waterbend),
        ActionSpaceKind::Discard => Ok(PromptKind::Discard),
        ActionSpaceKind::LegendRule => Ok(PromptKind::LegendRule),
        ActionSpaceKind::OrderTriggers => Ok(PromptKind::OrderTriggers),
        ActionSpaceKind::GameOver => Err(DecisionSurfaceError::GameOver),
    }
}

fn search_offer_verb(action: &Action) -> DecisionVerb {
    match action {
        Action::PlayLand { .. } => DecisionVerb::PlayLand,
        Action::CastSpell { .. } => DecisionVerb::Cast,
        Action::ActivateAbility { .. }
        | Action::ActivateCardAbility { .. }
        | Action::TurnFaceUp { .. }
        | Action::Foretell { .. } => DecisionVerb::ActivateAbility,
        Action::PassPriority { .. } => DecisionVerb::PassPriority,
        Action::DeclareAttacker { .. } => DecisionVerb::DeclareAttacker,
        Action::DeclareBlocker { .. } => DecisionVerb::DeclareBlocker,
        Action::ChooseTarget { .. } => DecisionVerb::ChooseTarget,
        Action::ScryCard {
            to_bottom: false, ..
        } => DecisionVerb::ScryKeep,
        Action::ScryCard {
            to_bottom: true, ..
        } => DecisionVerb::ScryBottom,
        Action::LearnTakeLesson { .. } => DecisionVerb::LearnTakeLesson,
        Action::LearnDiscard { .. } => DecisionVerb::LearnDiscard,
        Action::SelectCard { .. } => DecisionVerb::SelectCard,
        Action::Decline { .. } => DecisionVerb::Decline,
        Action::PayCost { .. } => DecisionVerb::PayCost,
        Action::ChooseMode { .. } => DecisionVerb::ChooseMode,
        Action::ChooseTrigger { .. } => DecisionVerb::ChooseTrigger,
        Action::WaterbendTap { .. } => DecisionVerb::WaterbendTap,
        Action::TapForMana { .. } => DecisionVerb::TapForMana,
    }
}
