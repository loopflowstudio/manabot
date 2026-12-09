//! Viewer-bound deck knowledge and construction of a private search world.
//! A hypothesis replaces physical printings before the ordinary sampler runs.
//! Match disclosure remains the authority for what a rollout policy can see.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::{
    agent::action::AgentError,
    cards::{content_pack::default_content_pack, deck_admission::admit_deck},
    decision::ObservationIdentity,
    flow::{game::Game, search::mix_seed},
    format,
    state::{
        card::CardDefId,
        deck::Deck,
        game_object::{CardId, ObjectId, ObjectKind, PlayerId},
        zone::ZoneType,
    },
};

type Counts = BTreeMap<CardDefId, usize>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HypothesisSeat {
    #[default]
    None,
    Player0,
    Player1,
}

impl HypothesisSeat {
    pub(crate) fn from_player(player: PlayerId) -> Self {
        match player.0 {
            0 => Self::Player0,
            1 => Self::Player1,
            _ => panic!("hypothesis seat out of range: {}", player.0),
        }
    }

    pub(crate) fn is_some(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(crate) fn matches(self, viewer: PlayerId) -> bool {
        matches!((self, viewer.0), (Self::Player0, 0) | (Self::Player1, 1))
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SeenLedger {
    /// The most copies of each opponent main-deck name this viewer ever saw together.
    main: Counts,
    /// Each opponent card taken from outside the game is a distinct sideboard copy.
    sideboard: Counts,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, eq, module = "managym"))]
#[serde(deny_unknown_fields)]
pub struct KnownDecklist {
    pub viewer: PlayerId,
    pub opponent: PlayerId,
    pub source_observation: ObservationIdentity,
    pub main_size: usize,
    pub sideboard_size: usize,
    pub known_main: BTreeMap<String, usize>,
    pub known_sideboard: BTreeMap<String, usize>,
    pub complete: bool,
}

/// One viewer-safe class requirement over hidden opponent slots that is not
/// already satisfied by unlocated copies in `known_decklist(viewer)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, eq, module = "managym"))]
#[serde(deny_unknown_fields)]
pub struct HiddenSlotClass {
    pub kind: String,
    pub candidates: Vec<String>,
    pub count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplingExhausted;

impl fmt::Display for SamplingExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no sampled deal satisfies retained selection commitments")
    }
}

impl std::error::Error for SamplingExhausted {}

#[derive(Debug)]
pub enum HypothesisError {
    Agent(AgentError),
    StaleSource,
    InvalidDeck(String),
    InfeasibleHypothesis,
    SamplingExhausted,
}

impl From<AgentError> for HypothesisError {
    fn from(error: AgentError) -> Self {
        Self::Agent(error)
    }
}

impl fmt::Display for HypothesisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Agent(error) => error.fmt(f),
            Self::StaleSource => f.write_str("known decklist is stale or inconsistent"),
            Self::InvalidDeck(reason) => write!(f, "invalid deck hypothesis: {reason}"),
            Self::InfeasibleHypothesis => {
                f.write_str("no deal fits the known cards and hidden slots")
            }
            Self::SamplingExhausted => SamplingExhausted.fmt(f),
        }
    }
}

impl std::error::Error for HypothesisError {}

/// Exact visible objects and definition minima owned by the viewer. A public
/// library rank or hand minimum does not identify its physical copy.
struct DeckEvidence {
    copies: BTreeMap<CardDefId, KnownCopies>,
    exact_objects: BTreeSet<ObjectId>,
}

#[derive(Default)]
struct KnownCopies {
    exact: usize,
    /// Additional copies accounted for only by hand minima or library ranks.
    unlocated: usize,
}

impl DeckEvidence {
    /// A simultaneous reveal joins the evidence before its cards move.
    fn read(game: &Game, owner: PlayerId, revealed: &[ObjectId]) -> Self {
        let viewer = PlayerId(1 - owner.0);
        let player = &game.state.players[owner.0];
        let captures: BTreeSet<_> = game.known_captures(viewer).collect();
        let is_card = |id| {
            default_content_pack()
                .definition(id)
                .is_some_and(|row| row.kind == ObjectKind::Card)
        };
        let mut copies = BTreeMap::<CardDefId, KnownCopies>::new();
        for (&id, &count) in &player.known_hand {
            if is_card(id) {
                copies.entry(id).or_default().unlocated = count as usize;
            }
        }
        let mut exact_objects = BTreeSet::new();
        let visible_objects = game.visible_objects(viewer);
        let exposed_hand = visible_objects.opponent_hand();
        let exposed_library = visible_objects.library(owner);
        for &card in player.deck.iter().chain(player.sideboard.iter()) {
            let object = game.state.object_of(card);
            let Some(zone) = game.state.zones.zone_of(object) else {
                continue;
            };
            let visible = match zone {
                ZoneType::Library => exposed_library.binary_search(&object).is_ok(),
                ZoneType::Hand => exposed_hand.contains(&object),
                _ => game.sees_printing(object, viewer),
            };
            if !visible && !captures.contains(&object) && !revealed.contains(&object) {
                continue;
            }
            let definition = if game.state.card_of(object) == Some(card) {
                game.state[object].retained_base().0
            } else {
                // Both physical cards of a meld share its visible appearance.
                game.state.cards[card].definition
            };
            let known = copies.entry(definition).or_default();
            known.exact += 1;
            if zone == ZoneType::Hand {
                known.unlocated = known.unlocated.saturating_sub(1);
            }
            exact_objects.insert(object);
        }
        let facts = game.library_facts(owner, viewer);
        if !facts.is_empty() {
            for (rank, object) in game.library_from_top(owner).enumerate() {
                if !exact_objects.contains(&object) {
                    if let Some(&definition) = facts.get(&rank).filter(|&&id| is_card(id)) {
                        copies.entry(definition).or_default().unlocated += 1;
                    }
                }
            }
        }
        Self {
            copies,
            exact_objects,
        }
    }

    fn main_counts<'a>(
        &'a self,
        sideboard: &'a Counts,
    ) -> impl Iterator<Item = (CardDefId, usize)> + 'a {
        self.copies.iter().filter_map(|(&id, copies)| {
            let total = copies.exact + copies.unlocated;
            let main = total.saturating_sub(sideboard.get(&id).copied().unwrap_or(0));
            (main > 0).then_some((id, main))
        })
    }
}

struct VisibleDeck {
    evidence: DeckEvidence,
    hidden: Vec<ObjectId>,
    outside: Vec<ObjectId>,
}

impl VisibleDeck {
    fn new(game: &Game, owner: PlayerId, evidence: DeckEvidence) -> Self {
        let mut hidden = Vec::new();
        let mut outside = Vec::new();
        let player = &game.state.players[owner.0];
        for &card in player.deck.iter().chain(player.sideboard.iter()) {
            let object = game.state.object_of(card);
            if game.state.zones.zone_of(object).is_none() {
                outside.push(object);
            } else if !evidence.exact_objects.contains(&object) {
                hidden.push(object);
            }
        }
        hidden.sort_unstable_by_key(|object| object.slot());
        outside.sort_unstable_by_key(|object| object.slot());
        Self {
            evidence,
            hidden,
            outside,
        }
    }

    fn rewrite(
        &self,
        game: &mut Game,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
    ) -> Result<(), HypothesisError> {
        let sideboard_taken = definition_counts(&known.known_sideboard);
        let mut outside = definition_counts(&deck.sideboard);
        let mut pool = definition_counts(&deck.main);
        for (&id, &count) in &sideboard_taken {
            subtract(&mut outside, id, count)?;
            *pool.entry(id).or_default() += count;
        }
        let mut free = pool.clone();
        for (&id, copies) in &self.evidence.copies {
            subtract(&mut pool, id, copies.exact)?;
            subtract(&mut free, id, copies.exact + copies.unlocated)?;
        }
        let content = default_content_pack();
        let foretell = free
            .iter()
            .filter(|(&id, _)| is_foretell_bearer(id))
            .map(|(_, count)| count)
            .sum::<usize>();
        let foretold = self
            .hidden
            .iter()
            .filter(|&&object| game.is_foretold(object))
            .count();
        if foretell < foretold
            || pool.values().sum::<usize>() != self.hidden.len()
            || outside.values().sum::<usize>() != self.outside.len()
        {
            return Err(HypothesisError::InfeasibleHypothesis);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut pool: Vec<_> = copies(pool).collect();
        pool.shuffle(&mut rng);
        for (object, id) in self
            .outside
            .iter()
            .copied()
            .zip(copies(outside))
            .chain(self.hidden.iter().copied().zip(pool))
        {
            let row = content.definition(id).expect("admitted printing");
            game.assign_sampled_printing(object, id, Arc::clone(&row.printed));
        }
        game.rebuild_sampled_roster(known.opponent, sideboard_taken);
        Ok(())
    }
}

fn named_counts(counts: Counts) -> BTreeMap<String, usize> {
    let content = default_content_pack();
    counts
        .into_iter()
        .map(|(id, count)| {
            (
                content.definition(id).expect("named printing").name.clone(),
                count,
            )
        })
        .collect()
}

fn definition_counts(counts: &BTreeMap<String, usize>) -> Counts {
    let content = default_content_pack();
    counts
        .iter()
        .map(|(name, &count)| {
            (
                content.definition_id(name).expect("admitted card name"),
                count,
            )
        })
        .collect()
}

fn subtract(pool: &mut Counts, id: CardDefId, count: usize) -> Result<(), HypothesisError> {
    let copies = pool.entry(id).or_default();
    *copies = copies
        .checked_sub(count)
        .ok_or(HypothesisError::InfeasibleHypothesis)?;
    Ok(())
}

fn copies(counts: Counts) -> impl Iterator<Item = CardDefId> {
    counts
        .into_iter()
        .flat_map(|(id, count)| std::iter::repeat_n(id, count))
}

fn is_foretell_bearer(id: CardDefId) -> bool {
    default_content_pack()
        .definition(id)
        .is_some_and(|row| row.foretell().is_some())
}

fn foretell_bearer_names() -> Vec<String> {
    format::eligible_cards()
        .filter(|card| card.foretell().is_some())
        .map(|card| card.name.clone())
        .collect()
}

fn known_counts(game: &Game, viewer: PlayerId, evidence: &DeckEvidence) -> (Counts, Counts) {
    let empty = SeenLedger::default();
    let seen = game.seen.as_ref().map_or(&empty, |seen| &seen[viewer.0]);
    let mut main = seen.main.clone();
    for (id, count) in evidence.main_counts(&seen.sideboard) {
        let current = main.entry(id).or_default();
        *current = (*current).max(count);
    }
    (main, seen.sideboard.clone())
}

impl KnownDecklist {
    fn from_evidence(
        game: &Game,
        viewer: PlayerId,
        evidence: &DeckEvidence,
    ) -> Result<Self, AgentError> {
        let opponent = PlayerId(1 - viewer.0);
        let player = &game.state.players[opponent.0];
        let viewer_hash = game
            .semantic_viewer_state_hash(viewer)
            .map_err(|error| AgentError(error.to_string()))?;
        let source_observation = game.observation_identity(viewer, viewer_hash);
        let (main, sideboard) = known_counts(game, viewer, evidence);
        Ok(Self {
            viewer,
            opponent,
            source_observation,
            main_size: player.deck.len(),
            sideboard_size: player.sideboard.len(),
            known_main: named_counts(main),
            known_sideboard: named_counts(sideboard),
            complete: game.state.disclosure.is_open(),
        })
    }

    fn admit(&self, source: &Game, deck: &Deck) -> Result<(), HypothesisError> {
        if let Some(issue) = admit_deck(deck).into_iter().next() {
            return Err(HypothesisError::InvalidDeck(issue.message));
        }
        for (section, counts, minimums, size) in [
            ("main", &deck.main, &self.known_main, self.main_size),
            (
                "sideboard",
                &deck.sideboard,
                &self.known_sideboard,
                self.sideboard_size,
            ),
        ] {
            if counts.values().sum::<usize>() != size {
                return Err(HypothesisError::InvalidDeck(format!(
                    "{section} must have {size} cards"
                )));
            }
            if let Some((name, count)) = minimums
                .iter()
                .find(|(name, count)| counts.get(*name).copied().unwrap_or(0) < **count)
            {
                let noun = if *count == 1 { "copy" } else { "copies" };
                return Err(HypothesisError::InvalidDeck(format!(
                    "{section} needs {count} {noun} of {name}"
                )));
            }
        }
        if self.complete && *deck != source.roster_deck(self.opponent) {
            return Err(HypothesisError::InvalidDeck(
                "deck differs from the disclosed list".into(),
            ));
        }
        Ok(())
    }
}

impl Game {
    /// Save the lower bounds at a visibility boundary. Explicit reveals
    /// join the current evidence before their objects move or are shuffled.
    pub(crate) fn remember_decklist(&mut self, owner: PlayerId, revealed: &[ObjectId]) {
        if !self.record_viewer_history {
            return;
        }
        let viewer = PlayerId(1 - owner.0);
        let empty = SeenLedger::default();
        let seen = self.seen.as_ref().map_or(&empty, |seen| &seen[viewer.0]);
        let evidence = DeckEvidence::read(self, owner, revealed);
        let counts: Vec<_> = evidence
            .main_counts(&seen.sideboard)
            .filter(|(id, count)| *count > seen.main.get(id).copied().unwrap_or(0))
            .collect();
        if !counts.is_empty() {
            let seen = self.seen.get_or_insert_with(Default::default);
            Arc::make_mut(seen)[viewer.0].main.extend(counts);
        }
    }

    pub(crate) fn remember_revealed_decklists(&mut self, revealed: &[ObjectId]) {
        for owner in [PlayerId(0), PlayerId(1)] {
            if revealed.iter().any(|object| {
                let card = &self.state[*object];
                card.owner == owner && card.is_card()
            }) {
                self.remember_decklist(owner, revealed);
            }
        }
    }

    pub(crate) fn remember_library_decklist(&mut self, owner: PlayerId) {
        let knowledge = &self.state.players[owner.0].known_library;
        let viewer = PlayerId(1 - owner.0);
        if !knowledge.public.is_empty()
            || self.shares_information(viewer, owner)
                && (!knowledge.own.is_empty() || self.looks_at_library_top(owner))
        {
            self.remember_decklist(owner, &[]);
        }
    }

    pub(crate) fn remember_sideboard_card(&mut self, owner: PlayerId, definition: CardDefId) {
        if !self.record_viewer_history {
            return;
        }
        self.remember_decklist(owner, &[]);
        let viewer = PlayerId(1 - owner.0);
        let seen = self.seen.get_or_insert_with(Default::default);
        *Arc::make_mut(seen)[viewer.0]
            .sideboard
            .entry(definition)
            .or_default() += 1;
    }

    pub fn known_decklist(&self, viewer: PlayerId) -> Result<KnownDecklist, AgentError> {
        if viewer.0 > 1 {
            return Err(AgentError(format!(
                "known_decklist: viewer {} out of range",
                viewer.0
            )));
        }
        let evidence = DeckEvidence::read(self, PlayerId(1 - viewer.0), &[]);
        KnownDecklist::from_evidence(self, viewer, &evidence)
    }

    /// Viewer-safe class requirements over hidden opponent slots that are not
    /// already covered by unlocated copies in `known_decklist(viewer)`.
    pub fn hidden_slot_classes(
        &self,
        viewer: PlayerId,
    ) -> Result<Vec<HiddenSlotClass>, AgentError> {
        if viewer.0 > 1 {
            return Err(AgentError(format!(
                "hidden_slot_classes: viewer {} out of range",
                viewer.0
            )));
        }
        let opponent = PlayerId(1 - viewer.0);
        let evidence = DeckEvidence::read(self, opponent, &[]);
        let visible = VisibleDeck::new(self, opponent, evidence);
        let foretold = visible
            .hidden
            .iter()
            .filter(|&&object| self.is_foretold(object))
            .count();
        if foretold == 0 {
            return Ok(Vec::new());
        }
        let (mut known_pool, known_sideboard) = known_counts(self, viewer, &visible.evidence);
        for (id, count) in known_sideboard {
            *known_pool.entry(id).or_default() += count;
        }
        let free_known_foretell: usize = known_pool
            .iter()
            .filter(|(&id, _)| is_foretell_bearer(id))
            .map(|(&id, &total)| {
                let occupied = visible
                    .evidence
                    .copies
                    .get(&id)
                    .map_or(0, |copies| copies.exact + copies.unlocated);
                total.saturating_sub(occupied)
            })
            .sum();
        let required = foretold.saturating_sub(free_known_foretell);
        if required == 0 {
            return Ok(Vec::new());
        }
        Ok(vec![HiddenSlotClass {
            kind: "foretold".into(),
            candidates: foretell_bearer_names(),
            count: required,
        }])
    }

    pub fn hypothesize_decklist(
        &self,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
    ) -> Result<Self, HypothesisError> {
        if self.hypothesized_for.is_some() {
            return Err(AgentError(
                "cannot hypothesize_decklist on an already-hypothesized branch".into(),
            )
            .into());
        }
        if known.viewer.0 > 1 {
            return Err(HypothesisError::StaleSource);
        }
        let opponent = PlayerId(1 - known.viewer.0);
        let evidence = DeckEvidence::read(self, opponent, &[]);
        if *known != KnownDecklist::from_evidence(self, known.viewer, &evidence)? {
            return Err(HypothesisError::StaleSource);
        }
        self.require_sampleable_prompt(known.viewer)?;
        known.admit(self, deck)?;
        let visible = VisibleDeck::new(self, opponent, evidence);
        self.deal_hypothesis(known, deck, seed, &visible)
    }

    fn deal_hypothesis(
        &self,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
        visible: &VisibleDeck,
    ) -> Result<Self, HypothesisError> {
        let viewer = known.viewer;
        let commitments = self.hidden_commitments(viewer);
        let mut branch = self.clone();
        let viewer_chooses = !self.is_game_over()
            && self.action_space().and_then(|space| space.player) == Some(viewer);
        let frame = viewer_chooses.then(|| {
            self.clone()
                .semantic_decision_frame()
                .expect("active chooser")
        });
        visible.rewrite(&mut branch, known, deck, seed)?;
        if !branch.hidden_commitments_feasible(&commitments) {
            return Err(HypothesisError::InfeasibleHypothesis);
        }
        branch.scrub_hypothesis(
            known,
            frame.as_ref().map(|frame| frame.fingerprint.as_str()),
            seed,
        );
        branch
            .determinize_with_commitments(viewer, &commitments, mix_seed(seed, 1))
            .map_err(|SamplingExhausted| HypothesisError::SamplingExhausted)?;
        let viewer_hash = branch
            .semantic_viewer_state_hash(viewer)
            .map_err(|error| AgentError(error.to_string()))?;
        let identity = branch.observation_identity(viewer, viewer_hash);
        let mut expected_identity = known.source_observation.clone();
        if !self.is_game_over() && !viewer_chooses {
            expected_identity.revision += 1;
        }
        if identity != expected_identity
            || !branch.library_knowledge_holds(viewer)
            || !branch.hand_knowledge_holds(known.opponent)
            || frame.as_ref().is_some_and(|before| {
                branch
                    .clone()
                    .semantic_decision_frame()
                    .map_or(true, |after| {
                        after.fingerprint != before.fingerprint
                            || after.object_candidates != before.object_candidates
                    })
            })
        {
            return Err(HypothesisError::InfeasibleHypothesis);
        }
        Ok(branch)
    }

    fn scrub_hypothesis(&mut self, known: &KnownDecklist, fingerprint: Option<&str>, seed: u64) {
        self.hypothesized_for = HypothesisSeat::from_player(known.viewer);
        self.decision_memory[known.opponent.0] = Default::default();
        *self.payment_cache.get_mut() = Default::default();
        self.semantic_object_candidates
            .get_mut()
            .retain(|address, _| fingerprint == Some(address.decision_fingerprint.as_str()));
        self.reseed(seed);
    }

    fn roster_deck(&self, owner: PlayerId) -> Deck {
        let player = &self.state.players[owner.0];
        let count = |roster: &[CardId]| {
            let mut counts = Counts::new();
            for &card in roster {
                *counts.entry(self.state.cards[card].definition).or_default() += 1;
            }
            named_counts(counts)
        };
        Deck::new(count(&player.deck), count(&player.sideboard))
    }

    fn rebuild_sampled_roster(&mut self, owner: PlayerId, mut taken: Counts) {
        let player = &self.state.players[owner.0];
        let mut cards: Vec<_> = player
            .deck
            .iter()
            .chain(player.sideboard.iter())
            .copied()
            .collect();
        cards.sort_unstable();
        let (mut deck, mut sideboard) = (Vec::new(), Vec::new());
        for card in cards {
            let remaining = taken.entry(self.state.cards[card].definition).or_default();
            if self
                .state
                .zones
                .zone_of(self.state.object_of(card))
                .is_none()
            {
                sideboard.push(card);
            } else if *remaining > 0 {
                *remaining -= 1;
                sideboard.push(card);
            } else {
                deck.push(card);
            }
        }
        let player = &mut self.state.players[owner.0];
        player.deck = deck.into();
        player.sideboard = sideboard.into();
    }
}

#[cfg(test)]
impl Game {
    pub(crate) fn hypothesis_sorted_by_old_printing(
        &self,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
    ) -> Result<Self, HypothesisError> {
        let evidence = DeckEvidence::read(self, known.opponent, &[]);
        let mut visible = VisibleDeck::new(self, known.opponent, evidence);
        visible
            .hidden
            .sort_by_key(|object| self.state[*object].retained_base().0);
        self.deal_hypothesis(known, deck, seed, &visible)
    }
}

#[cfg(test)]
mod tests;
