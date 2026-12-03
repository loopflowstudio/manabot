//! Viewer-safe text and bindings for the published decision. Action indexes
//! name slots in that decision, and node indexes name occurrences in this view.
mod choices;
mod combat;
mod delayed;
mod execution;
mod instructions;
mod nodes;
mod replacements;

#[cfg(test)]
pub(crate) use nodes::EventWord;
#[cfg(not(test))]
use nodes::EventWord;
pub(crate) use nodes::{Column, Node, NodeData};
use nodes::{EffectNode, ObjectNode, Player, Turn};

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

pub(crate) type Word = (u16, i32);
pub(crate) type Program = Vec<Word>;

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub text: usize,
    pub start: usize,
    pub end: usize,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Edge {
    pub kind: Word,
    pub source: usize,
    pub target: usize,
    pub span: Option<Span>,
    pub slot: usize,
    pub literal: Program,
    pub offered: Option<usize>,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ask {
    pub holder: usize,
    pub span: Span,
    pub remaining: Option<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecisionView {
    pub viewer: PlayerId,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub turn: usize,
    pub ask: Ask,
}

#[derive(Clone, Copy)]
enum EdgeKind {
    Answers,
    Source,
    Affects,
    Attached,
    Attacks,
    Blocks,
}

impl EdgeKind {
    const ALL: [Self; 6] = [
        Self::Answers,
        Self::Source,
        Self::Affects,
        Self::Attached,
        Self::Attacks,
        Self::Blocks,
    ];

    fn word(self) -> Word {
        variant(match self {
            Self::Answers => "Edge::Answers",
            Self::Source => "Edge::Source",
            Self::Affects => "Edge::Affects",
            Self::Attached => "Edge::Attached",
            Self::Attacks => "Edge::Attacks",
            Self::Blocks => "Edge::Blocks",
        })
    }
}

// A relationship can carry a field or a rule term as its answer, independent
// of the edge kernel's six kinds.
type Relation = (EdgeKind, Option<Word>);

pub(crate) fn field(name: &str) -> Word {
    (TokenKind::Field as u16, name_value(name))
}

pub(crate) fn variant(name: &str) -> Word {
    (TokenKind::Variant as u16, name_value(name))
}

fn answer(name: &str) -> Relation {
    (EdgeKind::Answers, Some(field(name)))
}

pub(crate) fn columns() -> Vec<(Word, Vec<Column>)> {
    nodes::columns()
}

pub(crate) fn words() -> Vec<Word> {
    let mut words = nodes::words();
    words.extend(EdgeKind::ALL.map(EdgeKind::word));
    words.extend([field(TERM), field(NEXT_TERM)]);
    words.extend(RULEBOOK.iter().map(|rule| variant(rule)));
    words.extend(
        LEXICON
            .iter()
            .map(|&(kind, name)| (kind as u16, name_value(name))),
    );
    let names = default_content_pack().name_candidates();
    words.extend(
        names
            .iter()
            .filter(|name| name.definition.is_none())
            .map(|name| replacements::name_text(&name.name)),
    );
    words
}

pub(crate) fn program(value: &impl Serialize) -> Result<Program, AgentError> {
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
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    offers: Vec<(Program, Vec<usize>)>,
    turn: usize,
    holder: Option<usize>,
    ask_text: Program,
    ask_span: Option<Span>,
    ask_term: Option<Word>,
    remaining: Option<i32>,
    ask_slot: usize,
    context: Vec<(Relation, usize)>,
}

impl Projection<'_> {
    fn node(&mut self, data: NodeData, definition: Option<CardDefId>, program: Program) -> usize {
        let index = self.nodes.len();
        self.nodes.push(Node {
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
        data: ObjectNode,
        definition: CardDefId,
        profile: SpellProfile,
        effects: &[Effect],
        exile_instead_of_graveyard: bool,
    ) -> Result<usize, AgentError> {
        let node = self.node(NodeData::Object(data), Some(definition), program(&effects)?);
        if let Some(word) = inset_word(profile) {
            self.nodes[node].programs.push(vec![word]);
        }
        if exile_instead_of_graveyard {
            self.nodes[node]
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
            self.instruction_edge(card, span, answer("grantee"), grantee, 0);
            if let Some(&source) = grant.source.and_then(|id| self.cards.get(&id)) {
                self.instruction_edge(card, span, (EdgeKind::Source, None), source, 0);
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
                    hand_count: game.state.zones.size(ZoneType::Hand, seat) as i32,
                    mulligans: opening.map_or(0, |o| o.mulligans[seat.0].into()),
                    kept_opening_hand: opening.is_some_and(|o| o.kept[seat.0]).into(),
                }),
                None,
                program(player.mana_pool.mana())?,
            );
            // A remembered printing at a depth identifies no particular object.
            for (position, definition) in game.library_facts(seat, self.viewer) {
                if let Some(card) = definition.catalog_id() {
                    self.nodes[node].programs.push(vec![
                        nodes::PlayerFact::KnownLibrary.word(),
                        (TokenKind::Integer as u16, position as i32 + 1),
                        (TokenKind::DefinitionRef as u16, card.0 as i32),
                    ]);
                }
            }
            // Public hand knowledge names a printing and a minimum count, not a slot.
            for (&definition, &count) in &player.known_hand {
                if let Some(card) = definition.catalog_id() {
                    self.nodes[node].programs.push(vec![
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
                NodeData::Object(ObjectNode {
                    zone: ZoneType::Battlefield as i32 + 1,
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
                    ..ObjectNode::default()
                }),
                game.observed_permanent_definition(self.viewer, perm),
                vec![],
            );
            for counter in perm.counters.iter() {
                self.nodes[node].programs.push(program(&counter)?);
            }
            if let Some(choice) = perm.chosen.as_deref() {
                self.entry_answer(node, choice)?;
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
                    self.object_edge(holder, link.exiled_object, answer("exiled_object"));
                }
            }
        }
        for (node, object, source) in preparations {
            self.nodes[node]
                .programs
                .push(program(&game.state[object].spell_effects)?);
            self.object_edge(node, source, (EdgeKind::Source, None));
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
        for effect in game.state.effects.iter() {
            let affected = match effect.affected {
                Affected::Object(object) => self.cards.get(&object).copied(),
                Affected::Player(seat) | Affected::NextSpell(seat) => {
                    self.targets.get(&Target::Player(seat)).copied()
                }
            };
            let Some(affected) = affected else { continue };
            let mut text = match &effect.modification {
                Modification::Copy(values) => {
                    let mut text = vec![variant("Modification::Copy")];
                    text.extend(
                        crate::cards::tokens::definition_tokens(
                            &values.definition,
                            default_content_pack(),
                        )
                        .map_err(|error| AgentError(error.to_string()))?
                        .into_iter()
                        .map(|(kind, value)| (kind as u16, value)),
                    );
                    text.extend(program(&effect.duration)?);
                    text
                }
                Modification::GrantActivated(ability) => program(&(
                    Modification::<i32>::GrantActivated(Box::new(
                        crate::cards::tokens::public_activation(ability),
                    )),
                    effect.duration,
                ))?,
                modification => program(&(modification, effect.duration))?,
            };
            if matches!(effect.affected, Affected::NextSpell(_)) {
                text.extend(program(
                    &crate::state::ability::ObjectSelector::NextSpellYouCast,
                )?);
            }
            let node = self.node(
                NodeData::Effect(EffectNode {
                    viewer_controls: (effect.controller == self.viewer).into(),
                    ..EffectNode::default()
                }),
                effect.source,
                text,
            );
            self.edge(node, affected, (EdgeKind::Affects, None));
            if let Some(source) = effect.source_object {
                self.object_edge(node, source, (EdgeKind::Source, None));
            }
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
        let ability = EffectNode {
            viewer_controls,
            stack_depth,
            x: item.x(),
        };
        Ok(match item {
            StackObject::Spell(s) => {
                let card = copy_face.unwrap_or_else(|| &self.game.state[s.object]);
                self.spell_node(
                    ObjectNode {
                        viewer_controls,
                        stack_depth,
                        is_copy: (copy_face.is_some() || !card.is_card()).into(),
                        from_prepared: s.from_prepared.into(),
                        kicked: s.kicked.into(),
                        x: s.x.into(),
                        zone: ZoneType::Stack as i32 + 1,
                        viewer_owns: (card.owner == self.viewer).into(),
                        ..ObjectNode::default()
                    },
                    card.definition_id,
                    s.profile,
                    &card.spell_effects_for_modes(&s.chosen_modes),
                    s.exile_instead_of_graveyard,
                )?
            }
            StackObject::TriggeredAbility(t) => self.node(
                NodeData::Effect(ability),
                Some(t.source_definition_id),
                program(&stacked_trigger_rule(t).shown(Some(&t.chosen_modes)))?,
            ),
            StackObject::ActivatedAbility(a) => self.node(
                NodeData::Effect(ability),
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
                self.object_edge(node, t.source_object(), (EdgeKind::Source, None));
                self.triggering_edge(node, t.context);
            }
            StackObject::ActivatedAbility(a) => {
                self.object_edge(node, a.source_object, (EdgeKind::Source, None));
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
                    self.object_edge(
                        self.cards[&permanent.object],
                        host,
                        (EdgeKind::Attached, None),
                    );
                }
            }
        }
    }

    fn cost_objects(&mut self, subject: usize, receipt: &PaymentReceipt) {
        for paid in receipt.contributions() {
            let role = match (paid.how, paid.toward) {
                (How::Tapped, Toward::Crew | Toward::Saddle) => answer("tapped"),
                (How::Tapped, Toward::Printed | Toward::Station) => answer("tapped"),
                (How::Discarded, _) => answer("discarded"),
                (How::Beheld, _) => answer("beheld"),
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
            NodeData::Object(ObjectNode {
                zone: zone as i32 + 1,
                viewer_owns: (owner == self.viewer).into(),
                ..ObjectNode::default()
            }),
            definition,
            vec![],
        )
    }

    fn card(&self, object: ObjectId) -> Result<usize, AgentError> {
        self.cards
            .get(&object)
            .copied()
            .ok_or_else(|| AgentError("offer names a card outside the viewer's board".into()))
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
            NodeData::Object(ObjectNode {
                zone: 0,
                ..ObjectNode::default()
            }),
            definition.map(CardDefId),
            vec![],
        )
    }

    fn edge(&mut self, source: usize, target: usize, (kind, label): Relation) -> &mut Edge {
        self.edges.push(Edge {
            kind: kind.word(),
            source,
            target,
            span: None,
            slot: 0,
            literal: label.into_iter().collect(),
            offered: None,
        });
        self.edges.last_mut().unwrap()
    }

    fn instruction_edge(
        &mut self,
        node: usize,
        span: (usize, usize),
        (kind, label): Relation,
        target: usize,
        slot: usize,
    ) -> &mut Edge {
        self.edges.push(Edge {
            source: node,
            target,
            kind: kind.word(),
            span: Some(Span {
                text: 0,
                start: span.0,
                end: span.1,
            }),
            slot,
            literal: label.into_iter().collect(),
            offered: None,
        });
        self.edges.last_mut().unwrap()
    }

    fn pile(&mut self, side: Option<Word>, members: &[usize], count: usize) -> usize {
        let mut text = vec![field("pile")];
        text.extend(side);
        text.extend(number(count as i32));
        let pile = self.node(NodeData::Effect(EffectNode::default()), None, text);
        for &member in members {
            self.edge(pile, member, answer("cards"));
        }
        pile
    }

    fn ask_on(&mut self, holder: usize) {
        self.holder = Some(holder);
    }

    fn object_edge(&mut self, source: usize, object: ObjectId, role: Relation) {
        if let Some(&target) = self.cards.get(&object) {
            self.edge(source, target, role);
        }
    }

    fn triggering_edge(&mut self, source: usize, context: Option<Target>) {
        let Some(context) = context else { return };
        if self.game.target_reference(context, self.viewer) != VisibleReference::default() {
            let target = self.target(context);
            self.edge(source, target, answer("context"));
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
            if let Some(amount) = amounts.get(slot) {
                self.bind_target(source, text, requirement, *target, answer("target"))?
                    .literal
                    .extend(number(amount));
            } else {
                self.bind_target(source, text, requirement, *target, answer("target"))?;
            }
        }
        Ok(())
    }

    fn bind_target(
        &mut self,
        source: usize,
        text: &Instructions<'_>,
        requirement: usize,
        target: Target,
        role: Relation,
    ) -> Result<&mut Edge, AgentError> {
        let (span, operand) = text.binding(requirement, &self.nodes[source].programs[0])?;
        let target = self.target(target);
        Ok(self.instruction_edge(source, (span.start, span.end), role, target, operand))
    }
}

/// Read the full viewer-safe position and its published question. The caller
/// can request a first-legal prefix after enforcing its own action capacity.
pub(crate) fn project(game: &Game, limit: usize) -> Result<DecisionView, AgentError> {
    let space = game
        .action_space()
        .ok_or_else(|| AgentError("decision view requires a decision".into()))?;
    let viewer = space
        .player
        .ok_or_else(|| AgentError("decision view requires a chooser".into()))?;
    let actions = &space.actions[..space.actions.len().min(limit)];
    let mut view = Projection {
        game,
        viewer,
        targets: HashMap::new(),
        cards: HashMap::new(),
        nodes: Vec::new(),
        edges: Vec::new(),
        offers: Vec::new(),
        turn: 0,
        holder: None,
        ask_text: Vec::new(),
        ask_term: None,
        ask_span: None,
        remaining: None,
        ask_slot: 0,
        context: Vec::new(),
    };
    view.board()?;
    view.exile_permissions()?;
    view.delayed_triggers()?;
    let turn = &game.state.turn;
    let playing = game.state.opening().is_none();
    let turn = Turn {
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
        step_after_passes: if space.kind == crate::agent::action::ActionSpaceKind::Priority
            && game.state.stack_objects.is_empty()
        {
            game.step_after_passes() as i32 + 1
        } else {
            0
        },
        remaining: 0,
    };
    view.turn = view.node(NodeData::Turn(turn), None, Vec::new());
    view.nodes[view.turn].programs = RULEBOOK.iter().map(|term| vec![variant(term)]).collect();
    view.decision(space.kind, actions)?;
    let holder = view.holder.unwrap_or(view.turn);
    let span = if let Some(span) = view.ask_span.take() {
        span
    } else {
        let programs = &mut view.nodes[holder].programs;
        let mut text = std::mem::take(&mut view.ask_text);
        if let Some(term) = view.ask_term {
            text.insert(0, term);
        }
        if let Some(amount) = view.remaining {
            text.extend(number(amount));
        }
        let end = text.len();
        let index = programs.iter().position(|p| *p == text).unwrap_or_else(|| {
            programs.push(text);
            programs.len() - 1
        });
        Span {
            text: index,
            start: 0,
            end,
        }
    };
    if let NodeData::Turn(turn) = &mut view.nodes[view.turn].data {
        turn.remaining = view.remaining.unwrap_or_default();
    }
    for (relation, target) in std::mem::take(&mut view.context) {
        let edge = view.edge(holder, target, relation);
        if holder != target {
            edge.span = Some(span.clone());
        }
    }
    let offers = std::mem::take(&mut view.offers);
    debug_assert_eq!(offers.len(), actions.len());
    for (action, (literal, targets)) in offers.into_iter().enumerate() {
        let target = match targets.as_slice() {
            [] => holder,
            [target] => *target,
            _ => unreachable!("each answer has at most one target"),
        };
        view.edges.push(Edge {
            kind: EdgeKind::Answers.word(),
            source: holder,
            target,
            span: Some(span.clone()),
            slot: view.ask_slot,
            literal,
            offered: Some(action),
        });
    }
    Ok(DecisionView {
        viewer,
        nodes: view.nodes,
        edges: view.edges,
        turn: view.turn,
        ask: Ask {
            holder,
            span,
            remaining: view.remaining,
        },
    })
}

const RULEBOOK: &[&str] = &[
    "Rule::Priority",
    "Rule::Attackers",
    "Rule::Blockers",
    "Rule::CombatDamage",
    "Rule::Triggers",
    "Rule::Replacements",
    "Rule::LegendRule",
    "Rule::Mulligan",
    "Rule::CleanupDiscard",
];

const TERM: &str = "answer_term";
const NEXT_TERM: &str = "next_answer_term";

fn literal(term: Option<Word>, text: Program) -> Program {
    match term {
        Some(term) => [field(TERM), term].into_iter().chain(text).collect(),
        None => text,
    }
}

fn terms(parts: Vec<Program>) -> Program {
    let mut literal = Vec::new();
    for part in parts.into_iter().filter(|part| !part.is_empty()) {
        if !literal.is_empty() {
            literal.push(field(NEXT_TERM));
        }
        literal.extend(part);
    }
    literal
}

const LEXICON: &[(TokenKind, &str)] = &[
    (TokenKind::Field, "accepting"),
    (TokenKind::Field, "additional_costs"),
    (TokenKind::Field, "attached_to"),
    (TokenKind::Field, "beheld"),
    (TokenKind::Field, "by"),
    (TokenKind::Field, "cards"),
    (TokenKind::Field, "chosen"),
    (TokenKind::Field, "context"),
    (TokenKind::Field, "controller"),
    (TokenKind::Field, "counters"),
    (TokenKind::Field, "counters_on_decline"),
    (TokenKind::Field, "damage"),
    (TokenKind::Field, "defender"),
    (TokenKind::Field, "discard_controller"),
    (TokenKind::Field, "discarded"),
    (TokenKind::Field, "distinct_names"),
    (TokenKind::Field, "division"),
    (TokenKind::Field, "exiled_object"),
    (TokenKind::Field, "face"),
    (TokenKind::Field, "face_down"),
    (TokenKind::Field, "face_up"),
    (TokenKind::Field, "first"),
    (TokenKind::Field, "free"),
    (TokenKind::Field, "from"),
    (TokenKind::Field, "grantee"),
    (TokenKind::Field, "grantor"),
    (TokenKind::Field, "group"),
    (TokenKind::Field, "hybrid"),
    (TokenKind::Field, "inherited"),
    (TokenKind::Field, "kept"),
    (TokenKind::Field, "looked"),
    (TokenKind::Field, "name"),
    (TokenKind::Field, "once_each_turn"),
    (TokenKind::Field, "opponent"),
    (TokenKind::Field, "order"),
    (TokenKind::Field, "owner"),
    (TokenKind::Field, "payment"),
    (TokenKind::Field, "permission"),
    (TokenKind::Field, "pile"),
    (TokenKind::Field, "player"),
    (TokenKind::Field, "prepared"),
    (TokenKind::Field, "recipient"),
    (TokenKind::Field, "remaining"),
    (TokenKind::Field, "remembered"),
    (TokenKind::Field, "resolving"),
    (TokenKind::Field, "revealed"),
    (TokenKind::Field, "sacrificed"),
    (TokenKind::Field, "second"),
    (TokenKind::Field, "selected"),
    (TokenKind::Field, "source"),
    (TokenKind::Field, "tapped"),
    (TokenKind::Field, "target"),
    (TokenKind::Field, "watched"),
    (TokenKind::Field, "waterbend"),
    (TokenKind::Field, "x"),
    (TokenKind::Variant, "Action::ActivateAbility"),
    (TokenKind::Variant, "Action::CastSpell"),
    (TokenKind::Variant, "Action::Decline"),
    (TokenKind::Variant, "Action::Foretell"),
    (TokenKind::Variant, "Action::LearnTakeLesson"),
    (TokenKind::Variant, "Action::PassPriority"),
    (TokenKind::Variant, "Action::PayCost"),
    (TokenKind::Variant, "Action::PlayLand"),
    (TokenKind::Variant, "Action::TurnFaceUp"),
    (TokenKind::Variant, "CostComponent::Behold"),
    (TokenKind::Variant, "CostComponent::Mana"),
    (TokenKind::Variant, "CostComponent::Sacrifice"),
    (TokenKind::Variant, "CostComponent::Tap"),
    (TokenKind::Variant, "CostComponent::TapPays"),
    (TokenKind::Variant, "CostComponent::TapPower"),
    (TokenKind::Variant, "Effect::AddCounters"),
    (TokenKind::Variant, "Effect::AddMana"),
    (TokenKind::Variant, "Effect::CastSpell"),
    (TokenKind::Variant, "Effect::ChoosePile"),
    (TokenKind::Variant, "Effect::Discard"),
    (TokenKind::Variant, "Effect::ExileLinked"),
    (TokenKind::Variant, "Effect::Learn"),
    (TokenKind::Variant, "Effect::LookAndSelect"),
    (TokenKind::Variant, "Effect::ManifestDread"),
    (TokenKind::Variant, "Effect::MayPay"),
    (TokenKind::Variant, "Effect::Modal"),
    (TokenKind::Variant, "Effect::PartitionPiles"),
    (TokenKind::Variant, "Effect::Proliferate"),
    (TokenKind::Variant, "Effect::Scry"),
    (TokenKind::Variant, "Effect::SelectCards"),
    (TokenKind::Variant, "Effect::Surveil"),
    (TokenKind::Variant, "Effect::Tap"),
    (TokenKind::Variant, "Effect::TargetClause"),
    (TokenKind::Variant, "LibraryEnd::Bottom"),
    (TokenKind::Variant, "Modification::Copy"),
    (TokenKind::Variant, "ObjectSelector::Chosen"),
    (TokenKind::Variant, "ReplacementEffect::EntersAsCopy"),
    (TokenKind::Variant, "ZoneType::Battlefield"),
    (TokenKind::Variant, "ZoneType::Library"),
];
