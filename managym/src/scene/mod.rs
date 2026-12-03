//! Scalar policy view at the published chooser's decision. Node and action
//! coordinates are gathers only. Every learned word describes public content.
mod combat;
mod delayed;
mod execution;
mod instructions;
mod nodes;
mod offers;
mod replacements;
#[cfg(test)]
pub(crate) mod tests;

use nodes::{
    Ability, Card, EdgeRole, EventWord, Node, NodeData, OfferRole, Operand, Permanent, Player,
    Prompt, PromptKind,
};

use self::instructions::Instructions;
use crate::{
    agent::{action::AgentError, observation::visit_visible_cards},
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, rules_tokens, TokenKind},
    },
    flow::{decision::Decision, resolution::stacked_trigger_rule},
    state::{
        ability::Effect,
        card::{CardDefId, SpellProfile},
        game_object::{ObjectId, PlayerId, Target},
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
#[derive(Clone)]
struct Offer {
    action: usize,
    operands: Vec<Operand>,
    focus: Vec<usize>,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all, name = "_Scene"))]
pub struct Scene {
    nodes: Vec<Node>,
    prompt_kind: Word,
    about: Option<usize>,
    edges: Vec<Edge>,
    offers: Vec<Offer>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Scene {
    #[staticmethod]
    fn words() -> Vec<Word> {
        nodes::words()
    }

    #[staticmethod]
    fn columns() -> Vec<(Word, Vec<nodes::Column>)> {
        nodes::columns()
    }
}

fn program(value: &impl Serialize) -> Result<Program, AgentError> {
    rules_tokens(value, default_content_pack()).map_err(|error| AgentError(error.to_string()))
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
    ) -> Result<usize, AgentError> {
        let node = self.node(NodeData::Spell(data), Some(definition), program(&effects)?);
        if let Some(word) = inset_word(profile) {
            self.scene.nodes[node].programs.push(vec![word]);
        }
        Ok(node)
    }

    fn board(&mut self) -> Result<(), AgentError> {
        let game = self.game;
        let seats = [self.viewer, game.next_player(self.viewer)];
        let decision = game.state.suspended_decision.as_ref().map(|s| &s.decision);
        for seat in seats {
            let player = &game.state.players[seat.0];
            let node = self.node(NodeData::Player(Player {
                life: player.life, is_viewer: (seat == self.viewer).into(),
                active: (seat == game.active_player()).into(),
                payer: matches!(decision, Some(Decision::ManaSpend {player, ..}) if *player == seat).into(),
                library_count: game.state.zones.size(ZoneType::Library, seat) as i32,
            }), None, program(player.mana_pool.mana())?);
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
                }),
                game.observed_permanent_definition(self.viewer, perm),
                vec![],
            );
            for counter in perm.counters.iter() {
                self.scene.nodes[node].programs.push(program(&counter)?);
            }
            self.targets.insert(Target::Permanent(id), node);
            self.cards.insert(perm.object, node);
        }
        self.combat_relations();
        self.standing_edges();
        // Concealed cards have public multiplicity but no object or printing join.
        let mut concealed = seats.map(|seat| {
            [ZoneType::Hand, ZoneType::Exile].map(|zone| game.state.zones.size(zone, seat))
        });
        let mut preparations = Vec::new();
        visit_visible_cards(game, self.viewer, |object, zone| {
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
            let pending = Ability {
                viewer_controls: (item.controller() == self.viewer).into(),
                stack_depth: (depth + 1) as i32,
            };
            let node = match item {
                StackObject::Spell(s) => {
                    let card = &game.state[s.object];
                    let node = self.spell_node(
                        nodes::Spell {
                            viewer_controls: pending.viewer_controls,
                            stack_depth: pending.stack_depth,
                            is_copy: (!card.is_card()).into(),
                            from_prepared: s.from_prepared.into(),
                            x: s.x.into(),
                        },
                        card.definition_id,
                        s.profile,
                        &card.spell_effects_for_modes(&s.chosen_modes),
                    )?;
                    self.cards.insert(s.object, node);
                    node
                }
                StackObject::TriggeredAbility(t) => self.node(
                    NodeData::Ability(pending),
                    Some(t.source_definition_id),
                    program(&stacked_trigger_rule(t).shown(Some(&t.chosen_modes)))?,
                ),
                StackObject::ActivatedAbility(a) => self.node(
                    NodeData::Ability(pending),
                    Some(a.source_definition_id),
                    program(&a.effects)?,
                ),
            };
            self.targets.insert(item.as_target(), node);
        }
        for item in game.state.stack_objects.iter() {
            let source = self.targets[&item.as_target()];
            match item {
                StackObject::Spell(s) => {
                    let text = Instructions::spell(&game.state[s.object], &s.chosen_modes);
                    self.bind(source, &text, &s.targets, &s.target_req_indices)?;
                }
                StackObject::TriggeredAbility(t) => {
                    let rule = stacked_trigger_rule(t);
                    let text = Instructions::new(rule.effects, &t.chosen_modes);
                    self.bind(source, &text, &t.targets, &t.target_req_indices)?;
                }
                StackObject::ActivatedAbility(a) => self.bind(
                    source,
                    &Instructions::whole(&a.effects),
                    &a.targets,
                    &a.target_req_indices,
                )?,
            }
        }
        Ok(())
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
        // Only departed targets are materialized while binding an instruction.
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
    ) {
        self.scene.edges.push(Edge {
            source: node,
            target,
            role: role.word(),
            span: Some(span),
            operand,
            amount: None,
        });
    }

    fn object_edge(&mut self, source: usize, object: ObjectId, role: EdgeRole) {
        if let Some(&target) = self.cards.get(&object) {
            self.edge(source, target, role);
        }
    }

    fn bind(
        &mut self,
        source: usize,
        text: &Instructions<'_>,
        targets: &[Target],
        requirements: &[usize],
    ) -> Result<(), AgentError> {
        for (slot, target) in targets.iter().enumerate() {
            let requirement = requirements.get(slot).copied().unwrap_or(0);
            let (span, operand) =
                text.binding(requirement, &self.scene.nodes[source].programs[0])?;
            let target = self.target(*target);
            self.instruction_edge(
                source,
                (span.start, span.end),
                EdgeRole::Target,
                target,
                operand,
            );
        }
        Ok(())
    }
}

pub(crate) fn project(game: &Game) -> Result<Scene, AgentError> {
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
            about: None,
            prompt_kind: PromptKind::Priority.word(),
            edges: vec![],
            offers: vec![],
        },
    };
    view.board()?;
    view.delayed_triggers()?;
    view.decision(space.kind, &space.actions)?;
    let turn = &game.state.turn;
    let prompt = Prompt {
        turn: turn.turn_number as i32,
        phase: turn.current_phase_kind() as i32 + 1,
        step: game.visible_step() as i32 + 1,
        step_after_passes: if view.scene.prompt_kind == PromptKind::Priority.word()
            && view.scene.about.is_none()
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
