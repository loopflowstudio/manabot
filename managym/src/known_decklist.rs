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
    state::{
        card::CardDefId,
        deck::Deck,
        game_object::{CardId, ObjectId, ObjectKind, PlayerId},
        zone::ZoneType,
    },
};

type Counts = BTreeMap<CardDefId, usize>;

#[derive(Clone, Debug, Default)]
pub(crate) struct SeenLedger {
    /// The most copies of each main-deck name the opponent ever saw together.
    main: Counts,
    /// Each card taken from outside the game is a distinct sideboard copy.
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
    exact: Counts,
    hand: Counts,
    library: Counts,
    exact_objects: BTreeSet<ObjectId>,
}

impl DeckEvidence {
    /// Additional objects are a simultaneous reveal, or exact slots the
    /// sampler must preserve. Sampling pins alone are never ledger evidence.
    fn read(game: &Game, owner: PlayerId, additional: &[ObjectId]) -> Self {
        let viewer = PlayerId(1 - owner.0);
        let player = &game.state.players[owner.0];
        let mut exact = Counts::new();
        let mut exact_hand = Counts::new();
        let mut exact_objects = BTreeSet::new();
        let has_decision = game.state.suspended_decision.is_some();
        let shares_hand = game.shares_information(viewer, owner);
        let exposed_library = game.exposed_library(viewer, owner);
        for &card in player.deck.iter().chain(&player.sideboard) {
            let object = game.state.object_of(card);
            let Some(zone) = game.state.zones.zone_of(object) else {
                continue;
            };
            let visible = match zone {
                ZoneType::Library => exposed_library.binary_search(&object).is_ok(),
                ZoneType::Hand if !shares_hand && !has_decision => false,
                _ => {
                    let reference = game.visible_reference(object, viewer);
                    // A face-up copy of a nameless permanent still has its own
                    // physical printing. The copy never contributes another card.
                    reference.definition.is_some()
                        || (reference.object.is_some() && !game.state[object].is_face_down())
                }
            };
            if !visible && !additional.contains(&object) {
                continue;
            }
            let definition = if game.state.card_of(object) == Some(card) {
                game.state[object].retained_base().0
            } else {
                // Both physical cards of a meld share its visible appearance.
                game.state.cards[card].definition
            };
            *exact.entry(definition).or_default() += 1;
            if zone == ZoneType::Hand {
                *exact_hand.entry(definition).or_default() += 1;
            }
            exact_objects.insert(object);
        }
        let is_card = |id| {
            default_content_pack()
                .definition(id)
                .is_some_and(|row| row.kind == ObjectKind::Card)
        };
        let hand = player
            .known_hand
            .iter()
            .filter(|(&id, _)| is_card(id))
            .filter_map(|(&id, &count)| {
                let missing =
                    (count as usize).saturating_sub(exact_hand.get(&id).copied().unwrap_or(0));
                (missing > 0).then_some((id, missing))
            })
            .collect();
        let mut library = Counts::new();
        let facts = game.library_facts(owner, viewer);
        if !facts.is_empty() {
            for (rank, object) in game.library_from_top(owner).enumerate() {
                if !exact_objects.contains(&object) {
                    if let Some(&definition) = facts.get(&rank).filter(|&&id| is_card(id)) {
                        *library.entry(definition).or_default() += 1;
                    }
                }
            }
        }
        Self {
            exact,
            hand,
            library,
            exact_objects,
        }
    }

    fn main_counts(self, sideboard: &Counts) -> Counts {
        let mut known = self.exact;
        for (id, count) in self.hand.into_iter().chain(self.library) {
            *known.entry(id).or_default() += count;
        }
        known.retain(|id, count| {
            *count = count.saturating_sub(sideboard.get(id).copied().unwrap_or(0));
            *count > 0
        });
        known
    }
}

struct VisibleDeck {
    evidence: DeckEvidence,
    hidden: Vec<ObjectId>,
    outside: Vec<ObjectId>,
}

impl VisibleDeck {
    fn read(game: &Game, viewer: PlayerId, owner: PlayerId) -> Self {
        let evidence = DeckEvidence::read(game, owner, &game.pinned_objects(viewer));
        let mut hidden = Vec::new();
        let mut outside = Vec::new();
        let player = &game.state.players[owner.0];
        for &card in player.deck.iter().chain(&player.sideboard) {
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
        subtract(&mut outside, &sideboard_taken)?;
        let mut pool = definition_counts(&deck.main);
        for (&id, &count) in &sideboard_taken {
            *pool.entry(id).or_default() += count;
        }
        subtract(&mut pool, &self.evidence.exact)?;
        let mut free = pool.clone();
        subtract(&mut free, &self.evidence.hand)?;
        subtract(&mut free, &self.evidence.library)?;
        let content = default_content_pack();
        let foretell = free
            .iter()
            .filter(|(id, _)| {
                content
                    .definition(**id)
                    .is_some_and(|row| row.foretell().is_some())
            })
            .map(|(_, count)| count)
            .sum::<usize>();
        let (foretold, _) = game.hidden_face_down_counts(known.opponent, known.viewer);
        if foretell < foretold as usize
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

fn subtract(pool: &mut Counts, counts: &Counts) -> Result<(), HypothesisError> {
    for (id, &count) in counts {
        let copies = pool.entry(*id).or_default();
        *copies = copies
            .checked_sub(count)
            .ok_or(HypothesisError::InfeasibleHypothesis)?;
    }
    pool.retain(|_, count| *count > 0);
    Ok(())
}

fn copies(counts: Counts) -> impl Iterator<Item = CardDefId> {
    counts
        .into_iter()
        .flat_map(|(id, count)| std::iter::repeat_n(id, count))
}

impl KnownDecklist {
    fn read(game: &Game, viewer: PlayerId) -> Result<Self, AgentError> {
        let opponent = PlayerId(1 - viewer.0);
        let player = &game.state.players[opponent.0];
        let viewer_hash = game
            .semantic_viewer_state_hash(viewer)
            .map_err(|error| AgentError(error.to_string()))?;
        let source_observation = game.observation_identity(viewer, viewer_hash);
        let empty = SeenLedger::default();
        let seen = game
            .state
            .seen
            .as_ref()
            .map_or(&empty, |seen| &seen[opponent.0]);
        let mut main = DeckEvidence::read(game, opponent, &[]).main_counts(&seen.sideboard);
        merge_maximums(&mut main, seen.main.iter().map(|(&id, &count)| (id, count)));
        Ok(Self {
            viewer,
            opponent,
            source_observation,
            main_size: player.deck.len(),
            sideboard_size: player.sideboard.len(),
            known_main: named_counts(main),
            known_sideboard: named_counts(seen.sideboard.clone()),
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
                return Err(HypothesisError::InvalidDeck(format!(
                    "{section} needs {count} copies of {name}"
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

fn merge_maximums(main: &mut Counts, counts: impl IntoIterator<Item = (CardDefId, usize)>) {
    for (id, count) in counts {
        let known = main.entry(id).or_default();
        *known = (*known).max(count);
    }
}

impl Game {
    /// Save the lower bounds at a visibility boundary. Explicit reveals
    /// join the current evidence before their objects move or are shuffled.
    pub(crate) fn remember_decklist(&mut self, owner: PlayerId, revealed: &[ObjectId]) {
        let empty = SeenLedger::default();
        let seen = self
            .state
            .seen
            .as_ref()
            .map_or(&empty, |seen| &seen[owner.0]);
        let mut counts = DeckEvidence::read(self, owner, revealed).main_counts(&seen.sideboard);
        counts.retain(|id, count| *count > seen.main.get(id).copied().unwrap_or(0));
        if !counts.is_empty() {
            let seen = self.state.seen.get_or_insert_with(Default::default);
            Arc::make_mut(seen)[owner.0].main.extend(counts);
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
        self.remember_decklist(owner, &[]);
        let seen = self.state.seen.get_or_insert_with(Default::default);
        *Arc::make_mut(seen)[owner.0]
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
        KnownDecklist::read(self, viewer)
    }

    pub fn hypothesize_decklist(
        &self,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
    ) -> Result<Self, HypothesisError> {
        if known.viewer.0 > 1 {
            return Err(HypothesisError::StaleSource);
        }
        if *known != KnownDecklist::read(self, known.viewer)? {
            return Err(HypothesisError::StaleSource);
        }
        self.require_sampleable_prompt(known.viewer)?;
        known.admit(self, deck)?;
        let visible = VisibleDeck::read(self, known.viewer, known.opponent);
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
        self.state.hypothesized_for = [false; 2];
        self.state.hypothesized_for[known.viewer.0] = true;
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
            .chain(&player.sideboard)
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
        player.deck = deck;
        player.sideboard = sideboard;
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
        let mut visible = VisibleDeck::read(self, known.viewer, known.opponent);
        visible
            .hidden
            .sort_by_key(|object| self.state[*object].retained_base().0);
        self.deal_hypothesis(known, deck, seed, &visible)
    }
}

#[cfg(test)]
mod tests;
