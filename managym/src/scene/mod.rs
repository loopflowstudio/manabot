//! Scalar policy view at the published chooser's decision. Node and action
//! coordinates are gathers only. Every learned word describes public content.
mod combat;
mod delayed;
mod execution;
mod instructions;
mod nodes;
mod offers;
#[cfg(feature = "python")]
pub(crate) mod packed;
mod replacements;
#[cfg(test)]
pub(crate) mod tests;

use nodes::{
    Ability, Card, EdgeRole, EventWord, Node, NodeData, OfferRole, Operand, Permanent, Player,
    Prompt, PromptKind,
};

use self::instructions::Instructions;
use crate::{
    agent::{
        action::AgentError,
        continuation::VisibleReference,
        observation::{visit_visible_cards, CastPermissionData},
        play_grant::PlayGrantTerms,
    },
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, rules_tokens, TokenKind},
    },
    flow::{
        cast_permission::PlayGrant, decision::Decision, game::PendingChoice,
        resolution::stacked_trigger_rule,
    },
    state::{
        ability::Effect,
        card::{CardDefId, SpellProfile},
        effect::{Affected, Modification},
        game_object::{Object, ObjectId, PlayerId, Target},
        mana::ManaCost,
        payment::{How, PaymentReceipt, Toward},
        stack_object::StackObject,
        zone::ZoneType,
    },
    Game,
};
#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

type Word = (u16, i32);
type Program = Vec<Word>;

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone)]
struct Edge {
    role: Word,
    source: usize,
    target: usize,
    span: Option<(usize, usize)>,
    operand: usize,
    amount: Option<i32>,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone)]
struct Offer {
    action: usize,
    action_type: i32,
    declared: bool,
    operands: Vec<Operand>,
    focus: Vec<usize>,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all, name = "_Scene"))]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct Scene {
    nodes: Vec<Node>,
    viewer: usize,
    prompt_kind: Word,
    edges: Vec<Edge>,
    offers: Vec<Offer>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Scene {
    #[staticmethod]
    fn pack<'py>(
        py: Python<'py>,
        scenes: Vec<PyRef<'py, Self>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        packed::PackedScenes::from_scenes(scenes.iter().map(|scene| &**scene)).tables(py)
    }

    #[staticmethod]
    fn words() -> Vec<Word> {
        let mut words = nodes::words();
        let names = default_content_pack().name_candidates();
        words.extend(
            names
                .iter()
                .filter(|name| name.definition.is_none())
                .map(|name| replacements::name_text(&name.name)),
        );
        words
    }

    #[staticmethod]
    fn columns() -> Vec<(Word, Vec<nodes::Column>)> {
        nodes::columns()
    }
}

fn program(value: &impl Serialize) -> Result<Program, AgentError> {
    rules_tokens(value, default_content_pack()).map_err(|error| AgentError(error.to_string()))
}

fn number(value: i32) -> Program {
    vec![(TokenKind::Integer as u16, value)]
}

fn target_amount(share: u8, division: i32) -> Option<i32> {
    let amount = if share > 0 {
        i32::from(share)
    } else {
        division
    };
    (amount > 0).then_some(amount)
}

/// The rules store whole-spell shares and per-clause divisions by target slot.
#[derive(Clone, Copy, Default)]
struct TargetAmounts<'a> {
    shares: &'a [u8],
    divisions: &'a [i32],
}

impl<'a> TargetAmounts<'a> {
    fn divisions(divisions: &'a [i32]) -> Self {
        Self {
            shares: &[],
            divisions,
        }
    }

    fn stack(item: &'a StackObject) -> Self {
        Self {
            shares: match item {
                StackObject::Spell(spell) => &spell.target_shares,
                _ => &[],
            },
            divisions: item.target_divisions(),
        }
    }

    fn get(self, slot: usize) -> Option<i32> {
        target_amount(
            self.shares.get(slot).copied().unwrap_or_default(),
            self.divisions.get(slot).copied().unwrap_or_default(),
        )
    }
}

/// Insets use the field that introduces their text in the printed catalog.
fn inset_word(profile: SpellProfile) -> Option<Word> {
    let field = match profile {
        SpellProfile::Adventure => "adventure",
        SpellProfile::Omen => "omen",
        SpellProfile::Front | SpellProfile::BackFace => return None,
    };
    Some((TokenKind::Field as u16, name_value(field)))
}

struct Projection<'a> {
    game: &'a Game,
    viewer: PlayerId,
    targets: HashMap<Target, usize>,
    cards: HashMap<ObjectId, usize>,
    scene: Scene,
    prompt_program: Program,
    prompt_operand: usize,
    prompt_edges: Vec<(EdgeRole, usize)>,
}

impl Projection<'_> {
    fn node(&mut self, data: NodeData, definition: Option<CardDefId>, program: Program) -> usize {
        let index = self.scene.nodes.len();
        self.scene.nodes.push(Node {
            data,
            programs: if program.is_empty() {
                Vec::new()
            } else {
                vec![program]
            },
            definition: definition.and_then(CardDefId::catalog_id).map(|d| d.0),
        });
        index
    }

    /// The program belongs to the current face. A prepared inset and its
    /// stack copy can both retain their source creature's catalog identity.
    fn spell_node(
        &mut self,
        data: nodes::Spell,
        definition: CardDefId,
        profile: SpellProfile,
        effects: &[Effect],
        exile_instead_of_graveyard: bool,
    ) -> Result<usize, AgentError> {
        let node = self.node(NodeData::Spell(data), Some(definition), program(&effects)?);
        if let Some(word) = inset_word(profile) {
            self.scene.nodes[node].programs.push(vec![word]);
        }
        if exile_instead_of_graveyard {
            self.scene.nodes[node]
                .programs
                .push(replacements::exile_instead_of_graveyard()?);
        }
        Ok(node)
    }

    fn permission_program(
        &self,
        grant: &PlayGrant,
        caster: PlayerId,
        cost: Option<ManaCost>,
    ) -> Result<Program, AgentError> {
        let terms = CastPermissionData::from_grant(self.game, grant, caster, cost);
        program(&PlayGrantTerms::of(
            &terms,
            self.game.state.players[self.viewer.0].id.0 as i32,
        ))
    }

    fn exile_permissions(&mut self) -> Result<(), AgentError> {
        let game = self.game;
        for grant in &game.state.cast_permissions.grants {
            if grant.prepared || game.state.zones.zone_of(grant.object) != Some(ZoneType::Exile) {
                continue;
            }
            let (Some(&card), Some(caster)) =
                (self.cards.get(&grant.object), game.grant_player(grant))
            else {
                continue;
            };
            let span = self.instruction_span(
                card,
                self.permission_program(grant, caster, game.grant_card_cast_cost(grant))?,
            );
            let grantee = self.target(Target::Player(caster));
            self.instruction_edge(card, span, EdgeRole::MayCast, grantee, 0);
            if let Some(&source) = grant.source.and_then(|id| self.cards.get(&id)) {
                self.instruction_edge(card, span, EdgeRole::GrantedBy, source, 0);
            }
        }
        Ok(())
    }

    fn board(&mut self) -> Result<(), AgentError> {
        let game = self.game;
        let seats = [self.viewer, game.next_player(self.viewer)];
        let decision = game.state.suspended_decision.as_ref().map(|s| &s.decision);
        let payer = match decision {
            Some(Decision::ManaSpend { player, .. } | Decision::ManaUpfront { player, .. }) => {
                Some(*player)
            }
            Some(Decision::Payment(payment)) => Some(payment.player),
            None => match game.pending_choice.as_ref() {
                Some(
                    PendingChoice::Pay { player, .. } | PendingChoice::KickerChoice { player, .. },
                ) => Some(*player),
                _ => None,
            },
            _ => None,
        };
        let opening = game.state.opening();
        for seat in seats {
            let player = &game.state.players[seat.0];
            let node = self.node(
                NodeData::Player(Player {
                    life: player.life,
                    is_viewer: (seat == self.viewer).into(),
                    active: (seat == game.active_player()).into(),
                    payer: (payer == Some(seat)).into(),
                    library_count: game.state.zones.size(ZoneType::Library, seat) as i32,
                    mulligans: opening.map_or(0, |o| o.mulligans[seat.0].into()),
                    kept_opening_hand: opening.is_some_and(|o| o.kept[seat.0]).into(),
                }),
                None,
                program(player.mana_pool.mana())?,
            );
            // A remembered printing at a depth identifies no particular object.
            for (position, definition) in game.library_facts(seat, self.viewer) {
                if let Some(card) = definition.catalog_id() {
                    self.scene.nodes[node].programs.push(vec![
                        nodes::PlayerFact::KnownLibrary.word(),
                        (TokenKind::Integer as u16, position as i32 + 1),
                        (TokenKind::DefinitionRef as u16, card.0 as i32),
                    ]);
                }
            }
            // Public hand knowledge names a printing and a minimum count, not a slot.
            for (&definition, &count) in &player.known_hand {
                if let Some(card) = definition.catalog_id() {
                    self.scene.nodes[node].programs.push(vec![
                        nodes::PlayerFact::KnownHand.word(),
                        (TokenKind::Integer as u16, count as i32),
                        (TokenKind::DefinitionRef as u16, card.0 as i32),
                    ]);
                }
            }
            self.targets.insert(Target::Player(seat), node);
        }
        let combat = game.state.combat.as_ref();
        let blockers: HashSet<_> = combat
            .into_iter()
            .flat_map(|c| c.attacker_to_blockers.values().flatten().copied())
            .collect();
        let blocked: HashSet<_> = combat
            .into_iter()
            .flat_map(|c| c.blocked.iter().copied())
            .collect();
        let permanents = seats
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        for (id, view) in game.characteristics_many(permanents) {
            let perm = game.state.permanents[id].as_ref().unwrap();
            let node = self.node(
                NodeData::Permanent(Permanent {
                    power: view.power,
                    toughness: view.toughness,
                    damage: perm.damage,
                    tapped: perm.tapped.into(),
                    attacking: perm.attacking.into(),
                    blocking: blockers.contains(&id).into(),
                    blocked: blocked.contains(&id).into(),
                    viewer_owns: (game.state[perm.object].owner == self.viewer).into(),
                    viewer_controls: (perm.controller == self.viewer).into(),
                    face_down: game.state[perm.object].is_face_down().into(),
                }),
                game.observed_permanent_definition(self.viewer, perm),
                vec![],
            );
            for counter in perm.counters.iter() {
                self.scene.nodes[node].programs.push(program(&counter)?);
            }
            if let Some(choice) = perm.chosen.as_deref() {
                self.entry_answer(node, choice)?;
            }
            self.targets.insert(Target::Permanent(id), node);
            self.cards.insert(perm.object, node);
        }
        for effect in game.state.effects.iter() {
            let Affected::Object(object) = effect.affected else {
                continue;
            };
            if !matches!(
                effect.modification,
                Modification::CantBeBlocked | Modification::BecomeCreature | Modification::Saddled
            ) {
                continue;
            }
            if let Some(&creature) = self.cards.get(&object) {
                let node = self.node(
                    NodeData::Effect(nodes::Controlled {
                        viewer_controls: (effect.controller == self.viewer).into(),
                    }),
                    effect.source,
                    program(&(&effect.modification, effect.duration))?,
                );
                self.edge(node, creature, EdgeRole::Affects);
                if let Some(source) = effect.source_object {
                    self.object_edge(node, source, EdgeRole::Source);
                }
            }
        }
        self.combat_relations();
        self.standing_edges();
        // Concealed cards have public multiplicity but no object or printing join.
        let mut concealed = seats.map(|seat| {
            [ZoneType::Hand, ZoneType::Exile].map(|zone| game.state.zones.size(zone, seat))
        });
        let mut preparations = Vec::new();
        let visible = game.visible_objects(self.viewer);
        visit_visible_cards(game, &visible, |object, zone| {
            if matches!(zone, ZoneType::Battlefield | ZoneType::Stack) {
                return;
            }
            let record = &game.state[object];
            let other = usize::from(record.owner != self.viewer);
            match zone {
                ZoneType::Hand => concealed[other][0] -= 1,
                ZoneType::Exile => concealed[other][1] -= 1,
                _ => {}
            }
            let node = self.zone_card(zone, record.owner, Some(record.definition_id));
            self.cards.insert(object, node);
            if let Some(source) = game.preparation_source(object) {
                preparations.push((node, object, source));
            }
        });
        for link in &game.state.exile_links {
            if game.state.zones.zone_of(link.exiled_object) == Some(ZoneType::Exile) {
                if let Some(&holder) = self.cards.get(&link.source) {
                    self.object_edge(holder, link.exiled_object, EdgeRole::Holds);
                }
            }
        }
        for (node, object, source) in preparations {
            self.scene.nodes[node]
                .programs
                .push(program(&game.state[object].spell_effects)?);
            self.object_edge(node, source, EdgeRole::PreparedBy);
        }
        for (seat, counts) in seats.into_iter().zip(concealed) {
            for (zone, count) in [ZoneType::Hand, ZoneType::Exile].into_iter().zip(counts) {
                for _ in 0..count {
                    self.zone_card(zone, seat, None);
                }
            }
        }
        // Allocate all occurrences first: a target may itself be a stack node.
        for (depth, item) in game.state.stack_objects.iter().rev().enumerate() {
            let node = self.stack_node(item, (depth + 1) as i32, None)?;
            if let StackObject::Spell(s) = item {
                self.cards.insert(s.object, node);
            }
            self.targets.insert(item.as_target(), node);
        }
        for item in game.state.stack_objects.iter() {
            let node = self.targets[&item.as_target()];
            self.stack_links(node, item, &Instructions::stack(game, item, None))?;
        }
        Ok(())
    }

    /// Pending copies use their own effective face and have no stack depth yet.
    fn stack_node(
        &mut self,
        item: &StackObject,
        stack_depth: i32,
        copy_face: Option<&Object>,
    ) -> Result<usize, AgentError> {
        let viewer_controls = (item.controller() == self.viewer).into();
        let ability = Ability {
            viewer_controls,
            stack_depth,
            x: item.x(),
        };
        Ok(match item {
            StackObject::Spell(s) => {
                let card = copy_face.unwrap_or_else(|| &self.game.state[s.object]);
                self.spell_node(
                    nodes::Spell {
                        viewer_controls,
                        stack_depth,
                        is_copy: (copy_face.is_some() || !card.is_card()).into(),
                        from_prepared: s.from_prepared.into(),
                        kicked: s.kicked.into(),
                        x: s.x.into(),
                    },
                    card.definition_id,
                    s.profile,
                    &card.spell_effects_for_modes(&s.chosen_modes),
                    s.exile_instead_of_graveyard,
                )?
            }
            StackObject::TriggeredAbility(t) => self.node(
                NodeData::Ability(ability),
                Some(t.source_definition_id),
                program(&stacked_trigger_rule(t).shown(Some(&t.chosen_modes)))?,
            ),
            StackObject::ActivatedAbility(a) => self.node(
                NodeData::Ability(ability),
                Some(a.source_definition_id),
                program(&a.effects)?,
            ),
        })
    }

    fn stack_links(
        &mut self,
        node: usize,
        item: &StackObject,
        text: &Instructions<'_>,
    ) -> Result<(), AgentError> {
        match item {
            StackObject::Spell(s) => self.cost_objects(node, &s.spent),
            StackObject::TriggeredAbility(t) => {
                self.object_edge(node, t.source_object(), EdgeRole::Source);
                self.triggering_edge(node, t.context);
            }
            StackObject::ActivatedAbility(a) => {
                self.object_edge(node, a.source_object, EdgeRole::Source);
                self.cost_objects(node, &a.paid);
            }
        }
        self.bind(
            node,
            text,
            item.targets(),
            item.target_req_indices(),
            TargetAmounts::stack(item),
        )
    }

    /// Join exact battlefield appearances after both seats have nodes.
    fn standing_edges(&mut self) {
        let game = self.game;
        for seat in [self.viewer, game.next_player(self.viewer)] {
            for id in game.iter_battlefield_including_phased_out(seat) {
                let permanent = game.state.permanents[id].as_ref().unwrap();
                if let Some(host) = permanent.attached_to {
                    self.object_edge(self.cards[&permanent.object], host, EdgeRole::AttachedTo);
                }
            }
        }
        for effect in game.state.effects.as_slice() {
            if let (Some(source), crate::state::effect::Affected::Object(affected)) =
                (effect.source_object, effect.affected)
            {
                if let Some(&node) = self.cards.get(&source) {
                    self.object_edge(node, affected, EdgeRole::Sustains);
                }
            }
        }
    }

    fn cost_objects(&mut self, subject: usize, receipt: &PaymentReceipt) {
        for paid in receipt.contributions() {
            let role = match (paid.how, paid.toward) {
                (How::Tapped, Toward::Crew | Toward::Saddle) => EdgeRole::TappedForPower,
                (How::Tapped, Toward::Printed | Toward::Station) => EdgeRole::TappedForCost,
                (How::Discarded, _) => EdgeRole::DiscardedForCost,
                (How::Beheld, _) => EdgeRole::BeheldForCost,
                _ => continue,
            };
            self.object_edge(subject, paid.object, role);
        }
    }

    fn zone_card(
        &mut self,
        zone: ZoneType,
        owner: PlayerId,
        definition: Option<CardDefId>,
    ) -> usize {
        self.node(
            NodeData::Card(Card {
                zone: zone as i32 + 1,
                viewer_owns: (owner == self.viewer).into(),
            }),
            definition,
            vec![],
        )
    }

    fn card(&self, object: ObjectId) -> Result<usize, AgentError> {
        self.cards
            .get(&object)
            .copied()
            .ok_or_else(|| AgentError("Scene offer names a card outside the viewer's board".into()))
    }

    fn target(&mut self, target: Target) -> usize {
        if let Some(&node) = self.targets.get(&target) {
            return node;
        }
        if let Target::GraveyardCard(object) = target {
            if let Some(&node) = self.cards.get(&object) {
                return node;
            }
        }
        // A reference can outlast the appearance it names.
        let reference = self.game.target_reference(target, self.viewer);
        let node = self.reference_node(reference.definition);
        self.targets.insert(target, node);
        node
    }

    fn reference_node(&mut self, definition: Option<u32>) -> usize {
        self.node(
            NodeData::Card(Card {
                zone: 0,
                viewer_owns: 0,
            }),
            definition.map(CardDefId),
            vec![],
        )
    }

    fn edge(&mut self, source: usize, target: usize, role: EdgeRole) -> &mut Edge {
        self.scene.edges.push(Edge {
            role: role.word(),
            source,
            target,
            span: None,
            operand: 0,
            amount: None,
        });
        self.scene.edges.last_mut().unwrap()
    }

    fn instruction_edge(
        &mut self,
        node: usize,
        span: (usize, usize),
        role: EdgeRole,
        target: usize,
        operand: usize,
    ) -> &mut Edge {
        self.scene.edges.push(Edge {
            source: node,
            target,
            role: role.word(),
            span: Some(span),
            operand,
            amount: None,
        });
        self.scene.edges.last_mut().unwrap()
    }

    fn object_edge(&mut self, source: usize, object: ObjectId, role: EdgeRole) {
        if let Some(&target) = self.cards.get(&object) {
            self.edge(source, target, role);
        }
    }

    fn triggering_edge(&mut self, source: usize, context: Option<Target>) {
        let Some(context) = context else { return };
        if self.game.target_reference(context, self.viewer) != VisibleReference::default() {
            let target = self.target(context);
            self.edge(source, target, EdgeRole::TriggeredBy);
        }
    }

    fn bind(
        &mut self,
        source: usize,
        text: &Instructions<'_>,
        targets: &[Target],
        requirements: &[usize],
        amounts: TargetAmounts<'_>,
    ) -> Result<(), AgentError> {
        for (slot, target) in targets.iter().enumerate() {
            let requirement = requirements.get(slot).copied().unwrap_or(0);
            self.bind_target(source, text, requirement, *target, EdgeRole::Target)?
                .amount = amounts.get(slot);
        }
        Ok(())
    }

    fn bind_target(
        &mut self,
        source: usize,
        text: &Instructions<'_>,
        requirement: usize,
        target: Target,
        role: EdgeRole,
    ) -> Result<&mut Edge, AgentError> {
        let (span, operand) = text.binding(requirement, &self.scene.nodes[source].programs[0])?;
        let target = self.target(target);
        Ok(self.instruction_edge(source, (span.start, span.end), role, target, operand))
    }
}

#[cfg(test)]
pub(crate) fn project(game: &Game) -> Result<Scene, AgentError> {
    project_with_offer_limit(game, usize::MAX)
}

pub(crate) fn project_with_offer_limit(game: &Game, limit: usize) -> Result<Scene, AgentError> {
    let space = game
        .action_space()
        .ok_or_else(|| AgentError("Scene requires a decision".into()))?;
    let viewer = space
        .player
        .ok_or_else(|| AgentError("Scene requires a chooser".into()))?;
    let mut view = Projection {
        game,
        viewer,
        targets: HashMap::new(),
        cards: HashMap::new(),
        prompt_program: vec![],
        prompt_operand: 0,
        prompt_edges: Vec::new(),
        scene: Scene {
            nodes: vec![],
            viewer: viewer.0,
            prompt_kind: PromptKind::Priority.word(),
            edges: vec![],
            offers: vec![],
        },
    };
    view.board()?;
    view.exile_permissions()?;
    view.delayed_triggers()?;
    view.decision(space.kind, &space.actions[..space.actions.len().min(limit)])?;
    let turn = &game.state.turn;
    let playing = game.state.opening().is_none();
    let prompt = Prompt {
        turn: turn.turn_number as i32,
        phase: if playing {
            turn.current_phase_kind() as i32 + 1
        } else {
            0
        },
        step: if playing {
            game.visible_step() as i32 + 1
        } else {
            0
        },
        step_after_passes: if view.scene.prompt_kind == PromptKind::Priority.word()
            && game.state.stack_objects.is_empty()
        {
            game.step_after_passes() as i32 + 1
        } else {
            0
        },
        operand: view.prompt_operand as i32,
    };
    let program = std::mem::take(&mut view.prompt_program);
    let source = view.node(NodeData::Prompt(prompt), None, program);
    for (role, target) in std::mem::take(&mut view.prompt_edges) {
        view.edge(source, target, role);
    }
    Ok(view.scene)
}
