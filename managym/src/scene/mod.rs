//! Viewer-safe text and bindings for the published decision. Action indexes
//! name slots in that decision, and node indexes name occurrences in this view.
mod choices;
mod combat;
mod coverage;
mod delayed;
mod execution;
mod instructions;
mod nodes;
pub(crate) mod numeric;
mod objects;
pub(crate) mod packed;
pub(crate) mod prepare;
mod replacements;
mod runtime_facts;
pub(crate) mod slabs;
#[cfg(test)]
pub(crate) mod tests;
mod words;

use words::{AnswerLabel, AskTerm, TextTerm};

#[cfg(feature = "python")]
use nodes::Column;
#[cfg(test)]
pub(crate) use nodes::EventWord;
#[cfg(not(test))]
use nodes::EventWord;
use nodes::{CardFrame, EffectNode, ObjectNode, Player, Turn};
use nodes::{Node, NodeData};

use self::instructions::Instructions;
use crate::{
    agent::{
        action::Action, continuation::VisibleReference, observation::CastPermissionData,
        play_grant::PlayGrantTerms,
    },
    cards::{
        content_pack::default_content_pack,
        tokens::{definition_tokens_unchecked, name_value, rules_tokens_unchecked, TokenKind},
    },
    flow::{
        cast_permission::PlayGrant, decision::Decision, game::PendingChoice,
        history_reads::HistoryReads, resolution::stacked_trigger_rule, statics::Characteristics,
    },
    permanent_details::remaining_activations,
    state::{
        ability::Effect,
        card::{
            CardDefId, DamageSource, PrintedCharacteristics, ReplacementEffect, Restriction,
            SpellProfile, StaticAbility,
        },
        effect::{Affected, Modification},
        game_object::{
            AttachmentTarget, Object, ObjectId, ObjectKind, PermanentId, PermanentLki, PlayerId,
            Target,
        },
        mana::Color,
        payment::{How, PaymentReceipt, Toward},
        permanent::{CounterKind, ValueChoice},
        permission::LeaveStack,
        stack_object::StackObject,
        subtype::CreatureTypes,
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

#[derive(Debug)]
pub enum SceneReadError {
    Projection {
        site: String,
        message: String,
    },
    #[cfg(any(feature = "python", test))]
    Word(Word),
}

impl std::fmt::Display for SceneReadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Projection { site, message } => {
                write!(formatter, "Scene projection at {site}: {message}")
            }
            #[cfg(any(feature = "python", test))]
            Self::Word(word) => write!(formatter, "unadmitted Scene program word {word:?}"),
        }
    }
}

impl SceneReadError {
    #[track_caller]
    pub(crate) fn projection(message: impl Into<String>) -> Self {
        let location = std::panic::Location::caller();
        Self::Projection {
            site: format!("{}:{}", location.file(), location.line()),
            message: message.into(),
        }
    }

    #[cfg(feature = "python")]
    pub fn site(&self) -> String {
        match self {
            Self::Projection { site, .. } => site.clone(),
            Self::Word(word) => format!("{word:?}"),
        }
    }
}

#[cfg(any(feature = "python", test))]
fn admit_words(words: impl IntoIterator<Item = Word>) -> Result<(), SceneReadError> {
    use crate::agent::record_vocabulary::PROGRAM_VOCABULARY;
    use std::sync::LazyLock;

    static SCENE_WORDS: LazyLock<HashSet<Word>> = LazyLock::new(|| {
        let mut words = PROGRAM_VOCABULARY.clone();
        words.extend(vocabulary_words());
        words
    });
    for word in words {
        let kind = TokenKind::of(word.0);
        if !kind.is_numeric() && kind != TokenKind::DefinitionRef && !SCENE_WORDS.contains(&word) {
            return Err(SceneReadError::Word(word));
        }
    }
    Ok(())
}

impl Scene {
    #[cfg(any(feature = "python", test))]
    pub(crate) fn admit(self) -> Result<Self, SceneReadError> {
        // The remaining words are typed node, edge and answer labels declared
        // by Scene itself. Verify runtime text before packing loses ownership.
        let programs = self.nodes.iter().flat_map(|node| &node.programs);
        let literals = self.edges.iter().map(|edge| &edge.literal);
        admit_words(programs.chain(literals).flatten().copied())?;
        Ok(self)
    }
}

#[cfg(test)]
#[test]
fn unadmitted_word_is_a_read_failure() {
    use crate::state::player::PlayerConfig;

    #[derive(Serialize)]
    struct SceneAdmissionFixture;

    let deck = std::collections::BTreeMap::from([("Island".to_owned(), 24)]);
    let game = Game::new(
        ["first", "second"]
            .map(|seat| PlayerConfig::new(seat, deck.clone()))
            .to_vec(),
        609,
        true,
    );
    let mut scene = project(&game).unwrap();
    let text = program(&SceneAdmissionFixture).unwrap();
    let word = text[0];
    scene.nodes[scene.turn].programs.push(text);
    assert!(matches!(scene.admit(), Err(SceneReadError::Word(missing)) if missing == word));
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub text: usize,
    pub start: usize,
    pub end: usize,
}

#[cfg_attr(feature = "python", pyclass(frozen))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Edge {
    label: Option<AnswerLabel>,
    pub kind: Word,
    pub source: usize,
    pub target: usize,
    pub span: Option<Span>,
    pub slot: usize,
    pub literal: Program,
    pub offered: Option<usize>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Edge {
    #[getter]
    fn kind(&self) -> Word {
        self.kind
    }

    #[getter]
    fn source(&self) -> usize {
        self.source
    }

    #[getter]
    fn target(&self) -> usize {
        self.target
    }

    #[getter]
    fn span(&self) -> Option<Span> {
        self.span
    }

    #[getter]
    fn slot(&self) -> usize {
        self.slot
    }

    #[getter]
    fn literal(&self) -> Program {
        self.literal.clone()
    }

    #[getter]
    fn offered(&self) -> Option<usize> {
        self.offered
    }

    #[getter]
    fn label(&self) -> Option<Word> {
        self.label.map(AnswerLabel::word)
    }
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ask {
    pub holder: usize,
    pub span: Span,
    pub remaining: Option<i32>,
}

#[cfg_attr(feature = "python", pyclass(frozen, name = "_Scene"))]
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub viewer: PlayerId,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    pub turn: usize,
    pub(crate) ask: Ask,
    action_metadata: Vec<(i32, bool)>,
    writer_graph_changed: bool,
    card_frames: bool,
}

#[cfg(feature = "python")]
#[pymethods]
impl Scene {
    #[staticmethod]
    fn pack(scenes: Vec<PyRef<'_, Self>>) -> packed::PackedScenesHandle {
        packed::PackedScenes::from_scenes(scenes.iter().map(|scene| &**scene)).into()
    }

    #[staticmethod]
    fn words() -> Vec<Word> {
        vocabulary_words()
    }

    #[staticmethod]
    #[pyo3(signature = (card_frames=false))]
    fn columns(card_frames: bool) -> Vec<(Word, Vec<Column>)> {
        nodes::columns(card_frames)
    }

    #[getter]
    fn card_frames(&self) -> bool {
        self.card_frames
    }

    #[getter]
    fn nodes(&self) -> Vec<Node> {
        self.nodes.clone()
    }

    #[getter]
    fn edges(&self) -> Vec<Edge> {
        self.edges.clone()
    }

    #[getter]
    fn turn(&self) -> usize {
        self.turn
    }

    #[getter]
    fn ask(&self) -> Ask {
        self.ask.clone()
    }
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
type Relation = (EdgeKind, Option<AnswerLabel>);

pub(crate) fn field(name: &str) -> Word {
    (TokenKind::Field as u16, name_value(name))
}

pub(crate) fn variant(name: &str) -> Word {
    (TokenKind::Variant as u16, name_value(name))
}

fn designation_term(designation: crate::state::permanent::Designation) -> TextTerm {
    use crate::state::permanent::Designation;
    match designation {
        Designation::Harnessed => TextTerm::Harnessed,
        Designation::Suspected => TextTerm::Suspected,
        Designation::Prepared => TextTerm::Prepared,
    }
}

fn answer(label: AnswerLabel) -> Relation {
    (EdgeKind::Answers, Some(label))
}

#[cfg(any(feature = "python", test))]
fn vocabulary_words() -> Vec<Word> {
    let mut words = nodes::words();
    words.extend(EdgeKind::ALL.map(EdgeKind::word));
    words.extend(AnswerLabel::ALL.iter().copied().map(AnswerLabel::word));
    words.extend(AskTerm::ALL.iter().copied().map(AskTerm::word));
    words.extend(TextTerm::ALL.iter().copied().map(TextTerm::word));
    words
}

fn effective_colors(game: &Game, id: ObjectId, added: u8) -> Option<Vec<Color>> {
    let bits = game.color_override_bits(id, added);
    (bits != 0).then(|| {
        Color::COLORS
            .into_iter()
            .filter(|color| bits & color.bit() != 0)
            .collect()
    })
}

pub(crate) fn program(value: &impl Serialize) -> Result<Program, SceneReadError> {
    rules_tokens_unchecked(value, default_content_pack())
        .map_err(|error| SceneReadError::projection(error.to_string()))
}

fn number(value: i32) -> Program {
    vec![(TokenKind::Integer as u16, value)]
}

fn fact(term: TextTerm, mut value: Program) -> Program {
    value.insert(0, term.word());
    value
}

/// Insets use the field that introduces their text in the printed catalog.
fn inset_word(profile: SpellProfile) -> Option<Word> {
    let field = match profile {
        SpellProfile::Adventure => "adventure",
        SpellProfile::Omen => "omen",
        SpellProfile::Swapped(keyword) => keyword.word(),
        SpellProfile::Front | SpellProfile::BackFace | SpellProfile::FaceDown => return None,
    };
    Some((TokenKind::Field as u16, name_value(field)))
}

struct Projection<'a> {
    game: &'a Game,
    reads: HistoryReads,
    viewer: PlayerId,
    card_frames: bool,
    has_outside_game: bool,
    targets: HashMap<Target, usize>,
    cards: HashMap<ObjectId, usize>,
    remembered_library: Vec<usize>,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    offers: Vec<(Program, Option<usize>)>,
    turn: usize,
    holder: Option<usize>,
    ask_text: Program,
    ask_span: Option<Span>,
    ask_term: Option<AskTerm>,
    remaining: Option<i32>,
    ask_slot: usize,
    context: Vec<(Relation, usize)>,
}

impl Projection<'_> {
    fn node(
        &mut self,
        mut data: NodeData,
        definition: Option<CardDefId>,
        program: Program,
    ) -> usize {
        let index = self.nodes.len();
        if self.card_frames {
            if let NodeData::Object(object) = &mut data {
                object.frame.get_or_insert_default();
            }
        }
        self.nodes.push(Node {
            data,
            programs: if program.is_empty() {
                Vec::new()
            } else {
                vec![program]
            },
            definition: definition.and_then(CardDefId::catalog_id).map(|d| d.0),
            count: 1.,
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
        leave_stack: LeaveStack,
    ) -> Result<usize, SceneReadError> {
        let node = self.node(NodeData::Object(data), Some(definition), program(&effects)?);
        if let Some(word) = inset_word(profile) {
            self.nodes[node].programs.push(vec![word]);
        }
        let consequence = match leave_stack {
            LeaveStack::Normal => None,
            LeaveStack::ExileInsteadOfGraveyard => {
                Some(replacements::exile_instead_of_graveyard()?)
            }
            route => Some(program(&route)?),
        };
        self.nodes[node].programs.extend(consequence);
        Ok(node)
    }

    fn permission_program(
        &self,
        grant: &PlayGrant,
        caster: PlayerId,
        face: &PrintedCharacteristics,
    ) -> Result<Program, SceneReadError> {
        let terms = CastPermissionData::from_grant(self.game, grant, caster, face);
        program(&PlayGrantTerms::of(
            &terms,
            self.game.state.players[self.viewer.0].id.0 as i32,
        ))
    }

    fn play_permissions(&mut self) -> Result<(), SceneReadError> {
        let game = self.game;
        for grant in &game.state.cast_permissions.grants {
            if grant.is_keyword(crate::state::permission::PlayKeyword::Prepared)
                || game.state.zones.zone_of(grant.object).is_none()
            {
                continue;
            }
            let (Some(&card), Some(caster)) =
                (self.cards.get(&grant.object), game.grant_player(grant))
            else {
                continue;
            };
            let Some(face) = game.grant_display_face(grant) else {
                continue;
            };
            let span = self.program_span(card, self.permission_program(grant, caster, face)?);
            let grantee = self.target(Target::Player(caster));
            self.instruction_edge(card, span, answer(AnswerLabel::Grantee), grantee, 0);
            if let Some(&source) = grant.source.and_then(|id| self.cards.get(&id)) {
                self.instruction_edge(card, span, (EdgeKind::Source, None), source, 0);
            }
        }
        Ok(())
    }

    fn board(&mut self, actions: &[Action]) -> Result<(), SceneReadError> {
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
                    PendingChoice::Pay { player, .. }
                    | PendingChoice::FreeCastChoice { player, .. }
                    | PendingChoice::CastCostChoice { player, .. }
                    | PendingChoice::HarmonizeTap { player, .. },
                ) => Some(*player),
                _ => None,
            },
            _ => None,
        };
        let opening = game.state.opening();
        let active = game.active_player();
        for seat in seats {
            let player = &game.state.players[seat.0];
            let node = self.node(
                NodeData::Player(Player {
                    life: player.life,
                    is_viewer: (seat == self.viewer).into(),
                    active: (seat == active).into(),
                    payer: (payer == Some(seat)).into(),
                    library_count: game.state.zones.size(ZoneType::Library, seat) as i32,
                    hand_count: game.state.zones.size(ZoneType::Hand, seat) as i32,
                    mulligans: opening.map_or(0, |o| o.mulligans[seat.0].into()),
                    kept_opening_hand: opening.is_some_and(|o| o.kept[seat.0]).into(),
                    lands_played_this_turn: if seat == active {
                        game.state.turn.lands_played as i32
                    } else {
                        0
                    },
                }),
                None,
                program(player.mana_pool.mana())?,
            );
            self.targets.insert(Target::Player(seat), node);
            runtime_facts::player_programs(game, seat, self.reads, &mut self.nodes[node].programs)?;
        }
        let spent_types = runtime_facts::spent_graveyard_types(game);
        let activation_limits = std::array::from_fn(|_| std::cell::OnceCell::new());
        let combat = game.state.combat.as_ref();
        let blocked: HashSet<_> = combat
            .into_iter()
            .flat_map(|c| c.blocked.iter().copied())
            .collect();
        let permanents = seats
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        for (id, view) in game.characteristics_many(permanents) {
            let perm = game.state.permanents[id].as_ref().unwrap();
            let object = &game.state[perm.object];
            let (power, toughness) = view.pt();
            let (exhausted_abilities, power_up_activations) =
                view.spent_activation_counts(perm, object.definition_id);
            // CR 400.7d: the appearance keeps the choices it was cast with (a
            // sneaked Karai returns to hand); a face-down permanent shows none.
            let cast = perm
                .spell_entry
                .as_deref()
                .filter(|_| !object.is_face_down());
            let frame = self.card_frames.then(|| CardFrame {
                plus_one_counters: perm.counter_count(CounterKind::PlusOnePlusOne),
                ..CardFrame::new(
                    &view.types,
                    view.is_legendary,
                    view.keywords,
                    game.object_mana_value(perm.object),
                )
            });
            let definition = game.observed_permanent_definition(self.viewer, perm);
            let node = self.node(
                NodeData::Object(ObjectNode {
                    zone: ZoneType::Battlefield as i32 + 1,
                    power,
                    toughness,
                    frame,
                    damage: perm.damage,
                    tapped: perm.tapped.into(),
                    attacking: perm.attacking.into(),
                    blocking: combat.is_some_and(|combat| combat.is_blocking(id)).into(),
                    blocked: blocked.contains(&id).into(),
                    viewer_owns: (object.owner == self.viewer).into(),
                    viewer_controls: (perm.controller == self.viewer).into(),
                    face_down: object.is_face_down().into(),
                    summoning_sick: (perm.without_continuous_control
                        && view.restricted_by_summoning_sickness())
                    .into(),
                    is_token: (object.kind() == ObjectKind::Token).into(),
                    kicked: cast.is_some_and(|entry| entry.kicked).into(),
                    x: cast.map_or(0, |entry| i32::from(entry.x)).into(),
                    exhausted_abilities,
                    ..ObjectNode::default()
                }),
                definition,
                vec![],
            );
            for counter in perm.counters.iter() {
                self.nodes[node].programs.push(program(&counter)?);
            }
            if let Some(keyword) = cast
                .filter(|_| !object.is_face_down())
                .and_then(|entry| entry.cast_keyword)
            {
                self.nodes[node]
                    .programs
                    .push(fact(TextTerm::CastWith, program(&keyword)?));
            }
            // CR 122.6: kinds put on this appearance this turn; `false` marks
            // those its controller did not put there.
            for (by, kind) in game.state.turn.counters_put_entries(perm.object) {
                let mut put = vec![TextTerm::CounterPutThisTurn.word()];
                put.extend(program(&kind)?);
                if by != perm.controller {
                    put.extend(program(&false)?);
                }
                self.nodes[node].programs.push(put);
            }
            if perm.entered_this_turn(game.state.turn.turn_number) {
                self.nodes[node]
                    .programs
                    .push(vec![TextTerm::EnteredThisTurn.word()]);
            }
            if power_up_activations > 0 {
                self.nodes[node].programs.push(vec![
                    TextTerm::PowerUpActivations.word(),
                    (TokenKind::Integer as u16, power_up_activations as i32),
                ]);
            }
            // CR 110.5 status and CR 701/717/723 designations: sparse flags and
            // numbers, so permanents differing only here never share a node.
            if perm.phased_out {
                self.nodes[node]
                    .programs
                    .push(vec![TextTerm::PhasedOut.word()]);
            }
            for designation in perm.designations.iter() {
                let term = designation_term(designation);
                self.nodes[node].programs.push(vec![term.word()]);
            }
            if perm.class_level > 0 {
                self.nodes[node].programs.push(vec![
                    TextTerm::ClassLevel.word(),
                    (TokenKind::Integer as u16, i32::from(perm.class_level())),
                ]);
            }
            for mode in perm.chosen_mode_indices() {
                self.nodes[node].programs.push(vec![
                    TextTerm::ChosenMode.word(),
                    (TokenKind::Integer as u16, mode as i32),
                ]);
            }
            // The owner can have a definition link behind a face-down object.
            // Layered facts still describe only its public battlefield face.
            let shown_face = definition
                .filter(|_| !object.is_face_down())
                .and_then(|id| default_content_pack().definition(id))
                .map(|row| row.printed.as_ref());
            runtime_facts::permanent_programs(
                game,
                id,
                &view,
                self.reads,
                spent_types.get(&perm.id).map_or(&[], Vec::as_slice),
                &activation_limits,
                &mut self.nodes[node].programs,
            )?;
            self.effective_characteristics(node, id, &view, shown_face)?;
            self.nodes[node].programs.push(fact(
                TextTerm::EffectiveCharacteristics,
                program(&(&view.types.types, view.keywords))?,
            ));
            if let Some(choice) = perm.chosen.as_deref() {
                self.entry_answer(node, choice)?;
            }
            self.targets.insert(Target::Permanent(id), node);
            self.cards.insert(perm.object, node);
        }
        self.combat_relations();
        self.standing_edges();
        self.combat_history_edges();
        self.zone_cards(seats)?;
        // Allocate all occurrences first: a target may itself be a stack node.
        for (depth, item) in game.state.stack_objects.iter().rev().enumerate() {
            let node = self.stack_node(item, (depth + 1) as i32, None)?;
            if let StackObject::Spell(s) = item {
                self.cards.insert(s.object, node);
            }
            self.targets.insert(item.as_target(), node);
        }
        self.sideboard(seats, actions);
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
                    let mut text = vec![TextTerm::Copy.word()];
                    text.extend(
                        definition_tokens_unchecked(&values.definition, default_content_pack())
                            .map_err(|error| SceneReadError::projection(error.to_string()))?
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
                Modification::Replacement(replacement)
                    if chosen_damage_source(replacement).is_some() =>
                {
                    // The chosen object is an edge, not a text literal.
                    let mut shown = replacement.clone();
                    if let ReplacementEffect::ModifyDamage { source, .. } = &mut *shown {
                        *source = DamageSource::Selected;
                    }
                    program(&(Modification::<i32>::Replacement(shown), effect.duration))?
                }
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
            if let Modification::Replacement(replacement) = &effect.modification {
                if let Some(chosen) = chosen_damage_source(replacement) {
                    self.object_edge(node, chosen, (EdgeKind::Source, None));
                }
            }
        }
        Ok(())
    }

    fn effective_characteristics(
        &mut self,
        node: usize,
        permanent: PermanentId,
        view: &Characteristics,
        shown: Option<&PrintedCharacteristics>,
    ) -> Result<(), SceneReadError> {
        let programs = &mut self.nodes[node].programs;
        if Color::bits(&view.colors) != shown.map_or(0, PrintedCharacteristics::color_bits) {
            programs.push(fact(TextTerm::EffectiveColors, program(&view.colors)?));
        }
        let all_types = view.creature_types.is_all();
        if view.subtypes.as_slice() != shown.map_or([].as_slice(), |face| face.subtypes.as_slice())
            || all_types != shown.is_some_and(PrintedCharacteristics::has_all_creature_types)
        {
            let mut subtypes = program(&view.subtypes)?;
            if all_types {
                subtypes.extend(program(&CreatureTypes::All)?);
            }
            programs.push(fact(TextTerm::EffectiveSubtypes, subtypes));
        }
        if view.name != shown.map_or("", |face| face.name.as_str()) {
            let mut name = vec![TextTerm::EffectiveName.word()];
            if !view.name.is_empty() {
                name.push((TokenKind::Text as u16, name_value(&view.name)));
            }
            programs.push(name);
        }
        if view.abilities_lost {
            programs.push(vec![TextTerm::AbilitiesLost.word()]);
        }
        for ability in remaining_activations(view) {
            programs.push(program(&crate::cards::tokens::public_activation(
                &ability.ability,
            ))?);
        }
        let printed_abilities = shown.filter(|_| !view.abilities_lost);
        if let Some(ward) = view
            .ward
            .as_ref()
            .filter(|ward| Some(*ward) != printed_abilities.and_then(PrintedCharacteristics::ward))
        {
            programs.push(fact(TextTerm::Ward, program(ward)?));
        }
        if view.firebending > 0 {
            programs.push(fact(
                TextTerm::GrantedFirebending,
                number(view.firebending.into()),
            ));
        }
        if self.game.cant_be_blocked(permanent) {
            programs.push(program(&Restriction::CantBeBlocked)?);
        }
        let hexproof_from_lost = printed_abilities.is_some_and(|face| {
            face.statics.iter().any(|ability| {
                matches!(ability, StaticAbility::HexproofFrom(_))
                    && !view.static_abilities.contains(ability)
            })
        });
        if hexproof_from_lost {
            programs.push(vec![TextTerm::HexproofFromLost.word()]);
        }
        for ability in &view.static_abilities {
            if matches!(
                ability,
                StaticAbility::HexproofFrom(_) | StaticAbility::Protection(_)
            ) && ((hexproof_from_lost && matches!(ability, StaticAbility::HexproofFrom(_)))
                || !printed_abilities.is_some_and(|face| face.statics.contains(ability)))
            {
                programs.push(program(ability)?);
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
    ) -> Result<usize, SceneReadError> {
        let viewer_controls = (item.controller() == self.viewer).into();
        let ability = EffectNode {
            viewer_controls,
            stack_depth,
            x: item.x(),
        };
        let node = match item {
            StackObject::Spell(s) => {
                let (card, frame, granted) = match copy_face {
                    Some(face) => (
                        face,
                        self.printed_frame(face, s.controller, || face.mana_value_with_x(s.x)),
                        None,
                    ),
                    None => {
                        let card = &self.game.state[s.object];
                        let keywords = self.game.spell_keywords(s.object, s.controller);
                        (
                            card,
                            self.live_frame(s.object, card, keywords),
                            (keywords != card.keywords).then_some(keywords),
                        )
                    }
                };
                let node = self.spell_node(
                    ObjectNode {
                        viewer_controls,
                        stack_depth,
                        is_copy: (copy_face.is_some() || !card.is_card()).into(),
                        from_prepared: s.from_prepared.into(),
                        kicked: s.kicked.into(),
                        x: s.x.into(),
                        zone: ZoneType::Stack as i32 + 1,
                        viewer_owns: (card.owner == self.viewer).into(),
                        face_down: card.is_face_down().into(),
                        ..frame
                    },
                    // CR 708.5: its controller may look at a face-down spell.
                    if card.is_face_down()
                        && self.game.shares_information(self.viewer, s.controller)
                    {
                        card.retained_base().0
                    } else {
                        card.definition_id
                    },
                    s.profile,
                    &card.spell_effects_for_modes(&s.chosen_modes),
                    s.leave_stack,
                )?;
                if let Some(name) = s.spent.creature_type() {
                    self.entry_answer(node, &ValueChoice::CreatureType(name.to_owned()))?;
                }
                if let Some(colors) =
                    effective_colors(self.game, s.object, self.game.global_added_colors())
                {
                    self.nodes[node]
                        .programs
                        .push(fact(TextTerm::EffectiveColors, program(&colors)?));
                }
                if let Some(keywords) = granted {
                    self.nodes[node].programs.push(fact(
                        TextTerm::EffectiveCharacteristics,
                        program(&(&card.types.types, keywords))?,
                    ));
                }
                node
            }
            StackObject::TriggeredAbility(t) => self.node(
                NodeData::Effect(ability),
                t.source_definition_id,
                program(&stacked_trigger_rule(t).shown(Some(&t.chosen_modes)))?,
            ),
            StackObject::ActivatedAbility(a) => self.node(
                NodeData::Effect(ability),
                Some(a.source_definition_id),
                program(&a.effects)?,
            ),
        };
        if copy_face.is_none() {
            runtime_facts::stack_object_programs(
                self.game,
                item,
                self.reads,
                &mut self.nodes[node].programs,
            )?;
        }
        Ok(node)
    }

    fn stack_links(
        &mut self,
        node: usize,
        item: &StackObject,
        text: &Instructions<'_>,
    ) -> Result<(), SceneReadError> {
        match item {
            StackObject::Spell(s) => {
                self.cost_objects(node, &s.spent);
                if let Some(defender) = s
                    .sneak_defender
                    .and_then(|d| self.game.attack_target_subject(d))
                {
                    let target = self.target(defender);
                    self.edge(node, target, (EdgeKind::Attacks, None));
                }
            }
            StackObject::TriggeredAbility(t) => {
                if let Some(source) = t.source_object() {
                    self.object_edge(node, source, (EdgeKind::Source, None));
                }
                self.triggering_edge(node, t.context);
            }
            StackObject::ActivatedAbility(a) => {
                self.object_edge(node, a.source_object, (EdgeKind::Source, None));
                self.cost_objects(node, &a.paid);
                if self.reads.reads(HistoryReads::COMBAT_HITS)
                    && self.game.state.permanent_of(a.source_object).is_none()
                {
                    for seat in self.game.state.turn.combat_players(a.source_object) {
                        let target = self.target(Target::Player(seat));
                        self.edge(node, target, answer(AnswerLabel::DealtCombatDamageTo));
                    }
                }
            }
        }
        self.bind(
            node,
            text,
            item.targets(),
            item.target_req_indices(),
            item.target_divisions(),
        )
    }

    /// Join exact battlefield appearances after both seats have nodes.
    fn standing_edges(&mut self) {
        let game = self.game;
        let turn = &game.state.turn;
        for seat in [self.viewer, game.next_player(self.viewer)] {
            for id in game.iter_battlefield_including_phased_out(seat) {
                let permanent = game.state.permanents[id].as_ref().unwrap();
                let source = self.cards[&permanent.object];
                if permanent.control_differs_from_entry {
                    let target = self.targets[&Target::Player(permanent.entry_controller())];
                    self.edge(source, target, answer(AnswerLabel::EntryController));
                }
                if self.reads.reads(HistoryReads::DAMAGE_PAIRS) && !turn.damage_pairs.is_empty() {
                    self.permanent_edges(
                        source,
                        turn.damage_pairs.recipients(permanent.object),
                        AnswerLabel::Damaged,
                    );
                }
                if self.reads.reads(HistoryReads::CREWED) && !turn.crewed_this_turn.is_empty() {
                    self.permanent_edges(
                        source,
                        turn.crewed_vehicles(permanent.object),
                        AnswerLabel::Crewed,
                    );
                }
                if let Some(host) = permanent
                    .attached_to
                    .and_then(|host| self.attachment_node(host))
                {
                    self.edge(source, host, (EdgeKind::Attached, None));
                }
                if let Some(ValueChoice::Objects(chosen)) = permanent.chosen.as_deref() {
                    self.permanent_edges(source, chosen.iter().copied(), AnswerLabel::Chosen);
                }
            }
        }
    }

    fn attachment_node(&mut self, host: AttachmentTarget) -> Option<usize> {
        match host {
            AttachmentTarget::Permanent(object) => self.replacement_object(object),
            AttachmentTarget::Player(seat) => self
                .targets
                .get(&Target::Player(PlayerId(seat as usize)))
                .copied(),
        }
    }

    fn cost_objects(&mut self, subject: usize, receipt: &PaymentReceipt) {
        for paid in receipt.contributions() {
            let role = match (paid.how, paid.toward) {
                (
                    How::Tapped,
                    Toward::Crew
                    | Toward::Saddle
                    | Toward::Printed
                    | Toward::Station
                    | Toward::Teamwork
                    | Toward::Harmonize,
                ) => answer(AnswerLabel::Tapped),
                (How::Discarded, _) => answer(AnswerLabel::Discarded),
                (How::Beheld, _) => answer(AnswerLabel::Beheld),
                (How::Blighted, _) => answer(AnswerLabel::Blighted),
                (How::Chosen, _) => answer(AnswerLabel::Chosen),
                _ => continue,
            };
            // The receipt names the card in hand that was chosen. Once the
            // discard has happened (CR 601.2h) the card is shown where it
            // was put.
            let object = match paid.how {
                How::Discarded if !self.cards.contains_key(&paid.object) => self
                    .game
                    .state
                    .zones
                    .successor(paid.object)
                    .unwrap_or(paid.object),
                _ => paid.object,
            };
            self.object_edge(subject, object, role);
        }
    }

    fn card(&self, object: ObjectId) -> Result<usize, SceneReadError> {
        self.cards.get(&object).copied().ok_or_else(|| {
            SceneReadError::projection("offer names a card outside the viewer's board")
        })
    }

    fn target(&mut self, target: Target) -> usize {
        if let Some(&node) = self.targets.get(&target) {
            return node;
        }
        if let Target::GraveyardCard(object) | Target::ExiledCard(object) = target {
            if let Some(&node) = self.cards.get(&object) {
                return node;
            }
        }
        // A reference can outlast the appearance it names.
        let reference = self.game.target_reference(target, self.viewer);
        let data = match target {
            Target::Permanent(id)
                if self.card_frames && self.game.permanent_object(id).is_none() =>
            {
                self.game
                    .departed_permanent_lki(id)
                    .map(Self::departed_frame)
            }
            Target::StackSpell(object)
            | Target::GraveyardCard(object)
            | Target::ExiledCard(object) => Some(self.reference_frame(object, reference)),
            _ => None,
        };
        let node = self.node(
            NodeData::Object(data.unwrap_or_default()),
            reference.definition.map(CardDefId),
            vec![],
        );
        self.targets.insert(target, node);
        node
    }

    fn reference_node(&mut self, object: ObjectId, reference: VisibleReference) -> usize {
        self.node(
            NodeData::Object(self.reference_frame(object, reference)),
            reference.definition.map(CardDefId),
            vec![],
        )
    }

    fn reference_frame(&self, object: ObjectId, reference: VisibleReference) -> ObjectNode {
        if !self.card_frames || reference == VisibleReference::default() {
            return ObjectNode::default();
        }
        if let Some(lki) = self.game.object_lki(object) {
            return Self::departed_frame(lki);
        }
        if reference.definition.is_some() {
            if let Some(spell) = self.game.state.spell_lki.get(&object) {
                return ObjectNode {
                    frame: Some(CardFrame {
                        mana_value: spell.mana_value.into(),
                        ..CardFrame::default()
                    }),
                    ..ObjectNode::default()
                };
            }
            if let Ok(card) = self.game.state.object(object) {
                return self.live_frame(object, card, card.keywords);
            }
        }
        ObjectNode::default()
    }

    fn departed_frame(lki: &PermanentLki) -> ObjectNode {
        ObjectNode::with_frame(
            (lki.power, lki.toughness),
            CardFrame {
                plus_one_counters: lki.counters.get(CounterKind::PlusOnePlusOne),
                ..CardFrame::new(
                    &lki.battlefield.types,
                    lki.battlefield.is_legendary,
                    lki.keywords,
                    lki.battlefield.mana_value,
                )
            },
        )
    }

    fn edge(&mut self, source: usize, target: usize, (kind, label): Relation) -> &mut Edge {
        self.edges.push(Edge {
            kind: kind.word(),
            source,
            target,
            span: None,
            slot: 0,
            label,
            literal: Vec::new(),
            offered: None,
        });
        self.edges.last_mut().unwrap()
    }

    fn instruction_edge(
        &mut self,
        node: usize,
        span: Span,
        relation: Relation,
        target: usize,
        slot: usize,
    ) -> &mut Edge {
        let edge = self.edge(node, target, relation);
        edge.span = Some(span);
        edge.slot = slot;
        edge
    }

    fn program_span(&mut self, node: usize, text: Program) -> Span {
        let programs = &mut self.nodes[node].programs;
        let span = Span {
            text: programs.len(),
            start: 0,
            end: text.len(),
        };
        programs.push(text);
        span
    }

    fn pile(&mut self, side: Option<Word>, members: &[usize], count: usize) -> usize {
        let mut text = vec![TextTerm::Pile.word()];
        text.extend(side);
        text.extend(number(count as i32));
        let pile = self.node(NodeData::Effect(EffectNode::default()), None, text);
        for &member in members {
            self.edge(pile, member, answer(AnswerLabel::Cards));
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
            self.edge(source, target, answer(AnswerLabel::Context));
        }
    }

    fn bind(
        &mut self,
        source: usize,
        text: &Instructions<'_>,
        targets: &[Target],
        requirements: &[usize],
        divisions: &[i32],
    ) -> Result<(), SceneReadError> {
        for (slot, target) in targets.iter().enumerate() {
            let requirement = requirements.get(slot).copied().unwrap_or(0);
            self.bind_target(
                source,
                text,
                requirement,
                *target,
                answer(AnswerLabel::Target),
                divisions.get(slot),
            )?;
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
        division: Option<&i32>,
    ) -> Result<(), SceneReadError> {
        let (span, operand) = text.binding(requirement, &self.nodes[source].programs[0])?;
        let target = self.target(target);
        let edge = self.instruction_edge(source, span, role, target, operand);
        if let Some(&amount) = division.filter(|&&amount| amount > 0) {
            edge.literal.extend(number(amount));
        }
        Ok(())
    }
}

/// Read the full viewer-safe position and its published question. The caller
/// can request a first-legal prefix after enforcing its own action capacity.
#[cfg(test)]
pub(crate) fn project(game: &Game) -> Result<Scene, SceneReadError> {
    project_with_offer_limit(game, usize::MAX, true)
}

pub(crate) fn project_with_offer_limit(
    game: &Game,
    limit: usize,
    card_frames: bool,
) -> Result<Scene, SceneReadError> {
    let space = game
        .action_space()
        .ok_or_else(|| SceneReadError::projection("Scene requires a decision"))?;
    let viewer = space
        .player
        .ok_or_else(|| SceneReadError::projection("Scene requires a chooser"))?;
    project_view(game, viewer, Some((space, limit)), card_frames)
}

/// Project the current state for one fixed viewer without following the acting
/// seat. When the viewer is the current chooser, the projection matches
/// `project_with_offer_limit`; otherwise it projects only the viewer-safe board
/// with zero offered actions (for critic bootstrapping at a rollout cut).
pub(crate) fn project_for_player(
    game: &Game,
    viewer: PlayerId,
    limit: usize,
    card_frames: bool,
) -> Result<Scene, SceneReadError> {
    if viewer.0 >= game.state.players.len() {
        return Err(SceneReadError::projection(format!(
            "player index {} is out of bounds",
            viewer.0
        )));
    }
    let decision = game
        .action_space()
        .filter(|space| space.player == Some(viewer))
        .map(|space| (space, limit));
    project_view(game, viewer, decision, card_frames)
}

fn project_view(
    game: &Game,
    viewer: PlayerId,
    decision: Option<(&crate::agent::action::ActionSpace, usize)>,
    card_frames: bool,
) -> Result<Scene, SceneReadError> {
    let full_actions = decision.map_or(&[][..], |(space, _)| space.actions.as_slice());
    let actions = decision.map_or(&[][..], |(space, limit)| {
        &space.actions[..space.actions.len().min(limit)]
    });
    let mut view = Projection {
        game,
        reads: game.history_reads(),
        viewer,
        card_frames,
        has_outside_game: false,
        targets: HashMap::new(),
        cards: HashMap::new(),
        remembered_library: Vec::new(),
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
    view.board(full_actions)?;
    view.play_permissions()?;
    view.delayed_triggers()?;
    let clock = &game.state.turn;
    let playing = game.state.opening().is_none();
    let priority_empty_stack = game
        .action_space()
        .is_some_and(|space| space.kind == crate::agent::action::ActionSpaceKind::Priority)
        && game.state.stack_objects.is_empty();
    let turn = Turn {
        turn: clock.turn_number as i32,
        phase: if playing {
            clock.current_phase_kind() as i32 + 1
        } else {
            0
        },
        step: if playing {
            game.visible_step() as i32 + 1
        } else {
            0
        },
        step_after_passes: if priority_empty_stack {
            game.step_after_passes() as i32 + 1
        } else {
            0
        },
        remaining: 0,
    };
    let day_night = clock
        .day_night
        .as_ref()
        .map(program)
        .transpose()?
        .unwrap_or_default();
    view.turn = view.node(NodeData::Turn(turn), None, day_night);
    if let Some((space, _)) = decision {
        view.decision(space.kind, actions)?;
    }
    let holder = view.holder.unwrap_or(view.turn);
    view.link_resolving_ability(holder);
    let span = if let Some(span) = view.ask_span.take() {
        span
    } else {
        let programs = &mut view.nodes[holder].programs;
        let mut text = std::mem::take(&mut view.ask_text);
        if let Some(term) = view.ask_term {
            text.insert(0, term.word());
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
            edge.span = Some(span);
        }
    }
    let offers = std::mem::take(&mut view.offers);
    debug_assert_eq!(offers.len(), actions.len());
    for (action, (literal, target)) in offers.into_iter().enumerate() {
        view.edges.push(Edge {
            kind: EdgeKind::Answers.word(),
            source: holder,
            target: target.unwrap_or(holder),
            span: Some(span),
            slot: view.ask_slot,
            label: None,
            literal,
            offered: Some(action),
        });
    }
    let mut scene = Scene {
        viewer,
        nodes: view.nodes,
        edges: view.edges,
        turn: view.turn,
        ask: Ask {
            holder,
            span,
            remaining: view.remaining,
        },
        action_metadata: actions
            .iter()
            .map(|action| {
                (
                    action.action_type() as i32,
                    action.declared().unwrap_or(false),
                )
            })
            .collect(),
        writer_graph_changed: view.has_outside_game,
        card_frames,
    };
    stack_objects(
        game,
        viewer,
        &mut scene,
        view.cards,
        &view.remembered_library,
    );
    Ok(scene)
}

/// Only fold appearances that have no individual graph bindings. A rules
/// equivalence class may still have one member named by a published offer.
fn stack_objects(
    game: &Game,
    viewer: PlayerId,
    view: &mut Scene,
    objects: HashMap<ObjectId, usize>,
    remembered_library: &[usize],
) {
    let mut bound = vec![false; view.nodes.len()];
    bound[view.ask.holder] = true;
    for edge in &view.edges {
        bound[edge.source] = true;
        bound[edge.target] = true;
    }
    // A remembered rank fixes a card's position even when no edge names it.
    for &row in remembered_library {
        view.writer_graph_changed |= bound[row];
        bound[row] = true;
    }
    let mut candidates: Vec<_> = objects
        .into_iter()
        .filter(|&(_, row)| !bound[row])
        .collect();
    candidates.sort_unstable_by_key(|&(_, row)| row);
    let objects: Vec<_> = candidates.iter().map(|&(object, _)| object).collect();
    let Some(reps) = game.interchangeable_object_reps(&objects, viewer) else {
        return;
    };
    let mut removed = vec![false; view.nodes.len()];
    for (i, rep) in reps.into_iter().enumerate() {
        let Some(rep) = rep else { continue };
        let (_, row) = candidates[i];
        let (_, representative) = candidates[rep];
        let node = &view.nodes[row];
        let first = &view.nodes[representative];
        if (node.definition, &node.data, &node.programs)
            == (first.definition, &first.data, &first.programs)
        {
            view.nodes[representative].count += node.count;
            removed[row] = true;
        }
    }
    let mut next = 0;
    let indexes: Vec<_> = removed
        .iter()
        .map(|&removed| {
            let row = next;
            next += usize::from(!removed);
            row
        })
        .collect();
    let mut row = 0;
    view.nodes.retain(|_| {
        let keep = !removed[row];
        row += 1;
        keep
    });
    view.turn = indexes[view.turn];
    view.ask.holder = indexes[view.ask.holder];
    for edge in &mut view.edges {
        edge.source = indexes[edge.source];
        edge.target = indexes[edge.target];
    }
}

fn literal(term: Option<Word>, text: Program) -> Program {
    match term {
        Some(term) => [TextTerm::AnswerTerm.word(), term]
            .into_iter()
            .chain(text)
            .collect(),
        None => text,
    }
}

/// Empty clauses contribute neither words nor a separator to the learned text.
fn append_term(text: &mut Program, part: Program) {
    if part.is_empty() {
        return;
    }
    if !text.is_empty() {
        text.push(TextTerm::NextAnswerTerm.word());
    }
    text.extend(part);
}

/// The object a "source of your choice" replacement was pinned to (CR 609.7a).
fn chosen_damage_source(replacement: &ReplacementEffect) -> Option<ObjectId> {
    match replacement {
        ReplacementEffect::ModifyDamage {
            source: DamageSource::Exact(chosen),
            ..
        } => Some(*chosen),
        _ => None,
    }
}
