//! Deal hidden slots and rebind retained private selections to the new zones.
//!
//! The selected count and predicate are commitments, not disposable offers.
//! `HiddenCommitments` reads every retained commitment from the root once for
//! one viewer. The samplers share hidden-slot assignment and apply one
//! exact-object mapping across active decisions, saved callers and captured
//! bindings, so the same selection cannot acquire two meanings on resume.

use std::{collections::BTreeMap, ops::Range};

use rand::{seq::SliceRandom, Rng};
use rand_chacha::ChaCha8Rng;

use crate::{
    flow::{
        decision::{
            Decision, EffectFrame, FrameCompletion, ResolutionCastOffer, ResolutionRef,
            SpendCompletion, SuspendedResolution,
        },
        game::{Game, GameState},
        proposed_event::{EventBatch, ProposedEvent},
        statics::Asker,
    },
    state::{
        ability::ObjectSelector,
        binding::{ObjectBinding, ZoneSelection},
        card::CardDefId,
        game_object::{ObjectId, PlayerId},
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

/// What a sampled world must honor for one viewer, read from the root once.
pub(crate) struct HiddenCommitments {
    pub(super) viewer: PlayerId,
    /// Exact objects no sampler may exchange for a same-definition copy:
    /// prospective public entrants, captures this viewer knows and library
    /// cards it inspects. Sorted and deduplicated.
    pinned: Vec<ObjectId>,
    /// Unknown hidden-zone objects a selection retains, each with every
    /// membership it must still satisfy. A deal assigns them distinct slots.
    slots: BTreeMap<ObjectId, RetainedSlot>,
    /// Active selections over a zone, in continuation order, with the count
    /// their zone must still be able to supply.
    minimums: Vec<SelectionMinimum>,
    /// Pending library inspections keyed by the root's inspected objects.
    /// Read at the root: a dealt world puts other objects on top, and the
    /// retained slots still name the root's objects.
    inspections: BTreeMap<ObjectId, Vec<InspectionSlot>>,
    /// Inspected library tops whose moves wait on an entry choice, read
    /// once at the root.
    inspected_groups: Vec<InspectedGroup>,
}

/// The top cards a look-and-select inspected while its picks' entry waits
/// on a replacement choice (a Clone's copy) and the rest wait for the
/// bottom: the waiting entrants and the rest, top first, as the root holds
/// them. A dealt world puts the group back on top in a random arrangement
/// that keeps what the viewer knows of each rank: the exact card on top
/// while it sees the top continuously (CR 401.5–6), otherwise the printing
/// it remembers there, not which copy. Seeing a card enter tells the viewer
/// it was inspected, not where it lay.
struct InspectedGroup {
    owner: PlayerId,
    objects: Vec<ObjectId>,
    /// The printing the viewer knows at each rank, top first.
    facts: Vec<Option<CardDefId>>,
    /// The member on top that the viewer sees now, which stays there.
    revealed_top: Option<ObjectId>,
}

/// A selection a retained card must still satisfy, with the exact source
/// object of the ability that chose it. Source-relative predicates ("with the
/// same name as this spell") are read against that object, live or departed.
#[derive(Clone, PartialEq, Eq)]
struct Retained {
    selection: ZoneSelection,
    ability_source: Option<ObjectId>,
}

impl Retained {
    fn any(selection: ZoneSelection) -> Self {
        Self {
            selection,
            ability_source: None,
        }
    }

    fn asker(&self) -> Asker<'static> {
        Asker::if_present(self.ability_source)
    }
}

#[derive(Default)]
struct RetainedSlot {
    selections: Vec<Retained>,
}

impl RetainedSlot {
    fn require(&mut self, source: &Retained) {
        if !self.selections.contains(source) {
            self.selections.push(source.clone());
        }
    }

    fn allows(&self, game: &Game, owner: PlayerId, zone: ZoneType, object: ObjectId) -> bool {
        self.selections
            .iter()
            .all(|source| matches_slot(game, source, owner, zone, object))
    }
}

/// Cards occupying each kind of hidden slot, in exile or battlefield order.
pub(crate) struct HiddenSlots {
    foretold: Vec<ObjectId>,
    face_down_exile: Vec<ObjectId>,
    manifests: Vec<ObjectId>,
}

impl HiddenSlots {
    pub(super) fn len(&self) -> usize {
        self.foretold.len() + self.face_down_exile.len() + self.manifests.len()
    }

    pub(super) fn cards(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.foretold
            .iter()
            .chain(&self.face_down_exile)
            .chain(&self.manifests)
            .copied()
    }

    pub(crate) fn exile_counts(&self) -> (u32, u32) {
        (
            self.foretold.len() as u32,
            self.face_down_exile.len() as u32,
        )
    }

    /// Give equivalent unseen pools the same starting order. A previous deal
    /// may have swapped printings between a manifest and other hidden slots.
    pub(super) fn shuffle_pool(&self, game: &Game, pool: &mut [ObjectId], rng: &mut impl Rng) {
        if !self.manifests.is_empty() {
            pool.sort_unstable_by_key(|object| {
                (game.state[*object].retained_base().0, object.slot())
            });
        } else {
            pool.sort_unstable_by_key(|object| object.slot());
        }
        pool.shuffle(rng);
    }

    /// Draw an ordered fill from a shuffled pool. On success the pool
    /// retains a uniform order for the remaining hand and library slots.
    /// An impossible fill leaves the pool and RNG untouched.
    pub(crate) fn draw(
        &self,
        game: &Game,
        pool: &mut Vec<ObjectId>,
        rng: &mut impl Rng,
    ) -> Option<Self> {
        let foretold_count = self.foretold.len();
        let bears_foretell =
            |object: ObjectId| game.state[object].retained_base().1.foretell().is_some();
        if pool.len() < self.len()
            || pool
                .iter()
                .filter(|&&object| bears_foretell(object))
                .take(foretold_count)
                .count()
                < foretold_count
        {
            return None;
        }
        let foretold = pool
            .extract_if(.., |object| bears_foretell(*object))
            .take(foretold_count)
            .collect();
        if foretold_count > 0 {
            // The first eligible cards are a uniform ordered draw, but
            // removing them favors ineligible cards near the front.
            pool.shuffle(rng);
        }
        Some(Self {
            foretold,
            face_down_exile: pool.drain(..self.face_down_exile.len()).collect(),
            manifests: pool.drain(..self.manifests.len()).collect(),
        })
    }

    /// Apply a complete draw. Manifest targets keep their public identities,
    /// and each face-down exile slot keeps its play grants.
    pub(crate) fn apply(
        self,
        game: &mut Game,
        owner: PlayerId,
        mut deal: Self,
        pool: &mut [ObjectId],
        hand: &mut [ObjectId],
        reserved: &mut [(usize, ObjectId)],
    ) {
        if !deal.manifests.is_empty() {
            let mapping = game.replace_manifest_backings(owner, &self.manifests, &deal.manifests);
            rebind(
                pool.iter_mut()
                    .chain(hand)
                    .chain(reserved.iter_mut().map(|(_, object)| object))
                    .chain(&mut deal.foretold)
                    .chain(&mut deal.face_down_exile),
                &mapping,
            );
        }
        if deal.foretold.is_empty() && deal.face_down_exile.is_empty() {
            return;
        }
        let exchange: Vec<_> = self
            .foretold
            .into_iter()
            .zip(deal.foretold)
            .chain(self.face_down_exile.into_iter().zip(deal.face_down_exile))
            .filter(|(old, new)| old != new)
            .collect();
        game.state.zones.exchange_face_down_exile(owner, &exchange);
        for grant in &mut game.state.cast_permissions.grants {
            if let Some((_, new)) = exchange.iter().find(|(old, _)| *old == grant.object) {
                grant.object = *new;
            }
        }
    }
}

struct SelectionMinimum {
    source: Retained,
    min: usize,
    hidden: bool,
}

/// One position in the proposed deal. Exact facts restrict the eligible
/// physical witnesses, and a retained selection can further restrict a slot.
struct DealSlot {
    zone: ZoneType,
    rank: Option<usize>,
    eligible: Vec<ObjectId>,
}

struct DealRequirement {
    witnesses: Vec<ObjectId>,
    positions: Vec<bool>,
}

/// Placement owned by a still-pending instruction. A prefix can be rebound
/// within its current top N; an already ordered choice keeps its exact rank.
struct InspectionSlot {
    owner: PlayerId,
    positions: Range<usize>,
    definition: Option<CardDefId>,
}

/// One name allocation to the hidden non-hand slots, foretold exile and
/// face-down manifests, and its ordered physical-copy count. Retained
/// selections condition this measure by feasibility, not by the number of
/// ways a player could have chosen the private subset.
struct HiddenAllocation {
    foretold: BTreeMap<String, u32>,
    unrestricted: BTreeMap<String, u32>,
    ways: u128,
}

/// Every card of `owner`'s `zone`.
fn zone_selection(owner: PlayerId, zone: ZoneType) -> ZoneSelection {
    ZoneSelection {
        owner,
        zone,
        predicate: CardPredicate::default(),
    }
}

fn hidden_from(game: &Game, source: &ZoneSelection, viewer: PlayerId) -> bool {
    matches!(source.zone, ZoneType::Hand | ZoneType::Library)
        && !game.shares_information(viewer, source.owner)
}

/// A hidden slot is judged by the printing its card retains, so a face-down
/// manifest standing for a name in the pool answers as that name.
fn matches_slot(
    game: &Game,
    source: &Retained,
    owner: PlayerId,
    zone: ZoneType,
    object: ObjectId,
) -> bool {
    source.selection.owner == owner
        && source.selection.zone == zone
        && game.printing_matches_predicate(object, &source.selection.predicate, source.asker())
}

impl HiddenCommitments {
    /// Whether a deal can fail to honor earlier choices. Unconstrained roots
    /// need no retry clone and no feasibility weighting.
    pub(crate) fn constrains(&self) -> bool {
        !self.slots.is_empty()
            || self
                .minimums
                .iter()
                .any(|minimum| minimum.hidden && minimum.min > 0)
    }

    pub(crate) fn constrains_opponent(&self) -> bool {
        let opponent = PlayerId(1 - self.viewer.0);
        self.slots_for(opponent).next().is_some() || self.hidden_minimums(opponent).next().is_some()
    }

    fn slots_for(&self, owner: PlayerId) -> impl Iterator<Item = (&ObjectId, &RetainedSlot)> {
        self.slots
            .iter()
            .filter(move |(_, slot)| slot.selections[0].selection.owner == owner)
    }

    fn hidden_minimums(&self, owner: PlayerId) -> impl Iterator<Item = &SelectionMinimum> {
        self.minimums.iter().filter(move |minimum| {
            minimum.source.selection.owner == owner && minimum.hidden && minimum.min > 0
        })
    }

    pub(crate) fn pins(&self, object: ObjectId) -> bool {
        self.pinned.binary_search(&object).is_ok()
    }

    /// Pinned cards currently in `owner`'s library: they rejoin the sampled
    /// library after the deal instead of entering the unseen pool.
    pub(crate) fn pinned_library_objects(&self, game: &Game, owner: PlayerId) -> Vec<ObjectId> {
        self.pinned
            .iter()
            .copied()
            .filter(|object| game.state.zones.contains(*object, ZoneType::Library, owner))
            .collect()
    }

    /// `owner`'s cards this viewer cannot see; see [`Game::unseen_objects`].
    pub(crate) fn unseen_objects(&self, game: &Game, owner: PlayerId) -> Vec<ObjectId> {
        unseen_objects(game, owner, self.viewer, &self.pinned)
    }

    /// `owner`'s library as the viewer's evidence places it at the root
    /// these commitments were read from (`evidence_order`).
    pub(crate) fn evidence_order(&self, game: &Game, owner: PlayerId) -> Vec<ObjectId> {
        evidence_order(game, owner, &self.inspected_groups, &self.pinned)
    }

    pub(crate) fn hidden_slots(&self, game: &Game, owner: PlayerId) -> HiddenSlots {
        game.hidden_slots(owner, self.viewer, &self.pinned)
    }
}

/// `owner`'s library from the top as the viewer's evidence places it, for
/// every reader of a known rank. Inside an inspected group a revealed top
/// stays where it is; at other ranks the viewer knows the printing at most,
/// not which copy lies there: each other public (`pinned`) member takes a
/// known rank of its printing, hidden members take the remaining known
/// ranks, and the rest fill the unknown ranks. Roots that
/// differ only in which copy lay where therefore read alike; a hidden member
/// at a known rank stands for a hidden card that must have that printing.
/// `groups` are read at the root the order describes.
fn evidence_order(
    game: &Game,
    owner: PlayerId,
    groups: &[InspectedGroup],
    pinned: &[ObjectId],
) -> Vec<ObjectId> {
    let mut order: Vec<ObjectId> = game.library_from_top(owner).collect();
    let printing = |object: &ObjectId| game.state[*object].retained_base().0;
    for group in groups.iter().filter(|group| group.owner == owner) {
        let mut arranged: Vec<Option<ObjectId>> = vec![None; group.objects.len()];
        arranged[0] = group.revealed_top;
        let (public, hidden): (Vec<ObjectId>, Vec<ObjectId>) = group
            .objects
            .iter()
            .filter(|object| Some(**object) != group.revealed_top)
            .partition(|object| pinned.binary_search(object).is_ok());
        let mut unfit = Vec::new();
        for member in public {
            match (0..arranged.len()).find(|&rank| {
                arranged[rank].is_none() && group.facts[rank] == Some(printing(&member))
            }) {
                Some(rank) => arranged[rank] = Some(member),
                None => unfit.push(member),
            }
        }
        let mut hidden = hidden.into_iter();
        for rank in 0..arranged.len() {
            if arranged[rank].is_none() && group.facts[rank].is_some() {
                arranged[rank] = hidden.next();
            }
        }
        let mut rest = unfit.into_iter().chain(hidden);
        for (rank, slot) in arranged.into_iter().enumerate() {
            if let Some(object) = slot.or_else(|| rest.next()) {
                order[rank] = object;
            }
        }
    }
    order
}

fn unseen_objects(
    game: &Game,
    owner: PlayerId,
    viewer: PlayerId,
    pinned: &[ObjectId],
) -> Vec<ObjectId> {
    let zones: &[ZoneType] = if owner == viewer {
        &[ZoneType::Library]
    } else {
        &[ZoneType::Hand, ZoneType::Library]
    };
    let size = zones
        .iter()
        .map(|&zone| game.state.zones.size(zone, owner))
        .sum();
    let mut objects = Vec::with_capacity(size);
    for &zone in zones {
        let entries = game.state.zones.zone_objects(zone, owner).iter().copied();
        if zone == ZoneType::Library && !pinned.is_empty() {
            objects.extend(entries.filter(|object| !pinned.contains(object)));
        } else {
            objects.extend(entries);
        }
    }
    let unpinned = |object: &ObjectId| pinned.binary_search(object).is_err();
    objects.extend(
        game.hidden_face_down_exile(owner, viewer)
            .into_iter()
            .filter(unpinned),
    );
    objects.extend(game.hidden_manifests(owner, viewer).filter(unpinned));
    objects
}

impl GameState {
    /// Captured bindings held by trigger occurrences outside the suspended
    /// continuation: waiting, queued, in the detached placement round, and
    /// on the stack.
    fn trigger_bindings(&self) -> impl Iterator<Item = &ObjectBinding> {
        let placing = self
            .trigger_placement
            .iter()
            .flat_map(|placement| placement.remaining.iter().chain(placement.placing.iter()));
        let stacked = self.stack_objects.iter().filter_map(|object| match object {
            StackObject::TriggeredAbility(trigger) => Some(trigger),
            _ => None,
        });
        self.delayed_triggers
            .iter()
            .flat_map(|trigger| &trigger.remembered)
            .chain(
                self.pending_triggers
                    .iter()
                    .flat_map(|trigger| &trigger.remembered),
            )
            .chain(placing.flat_map(|trigger| &trigger.remembered))
            .chain(stacked.flat_map(|trigger| &trigger.remembered))
    }

    fn trigger_bindings_mut(&mut self) -> impl Iterator<Item = &mut ObjectBinding> {
        let placing = self.trigger_placement.iter_mut().flat_map(|placement| {
            placement
                .remaining
                .iter_mut()
                .chain(placement.placing.iter_mut())
        });
        let stacked = self
            .stack_objects
            .iter_mut()
            .filter_map(|object| match object {
                StackObject::TriggeredAbility(trigger) => Some(trigger),
                _ => None,
            });
        self.delayed_triggers
            .iter_mut()
            .flat_map(|trigger| &mut trigger.remembered)
            .chain(
                self.pending_triggers
                    .iter_mut()
                    .flat_map(|trigger| &mut trigger.remembered),
            )
            .chain(placing.flat_map(|trigger| &mut trigger.remembered))
            .chain(stacked.flat_map(|trigger| &mut trigger.remembered))
    }
}

impl Game {
    /// A whole-zone inspection pins that zone while its caller is suspended.
    /// A library-only selection grants no access to the opponent's hand.
    pub(crate) fn inspects_zone(&self, viewer: PlayerId, owner: PlayerId, zone: ZoneType) -> bool {
        matches!(zone, ZoneType::Hand | ZoneType::Library)
            && (self.searches_private_zones(viewer, owner)
                || self
                    .state
                    .suspended_decision
                    .as_ref()
                    .is_some_and(|suspended| {
                        suspended.decisions().any(|decision| {
                            matches!(decision, Decision::SelectCards { player, from: Some(source), .. }
                                if source.owner == owner && source.zone == zone
                                    && self.shares_information(viewer, *player))
                        })
                    }))
    }

    /// Exact opponent hand objects the viewer can see at this decision.
    /// A remembered name alone gives no permission to identify a hand slot.
    pub(crate) fn exposed_opponent_hand(&self, viewer: PlayerId) -> Vec<ObjectId> {
        let owner = PlayerId(1 - viewer.0);
        let hand = self.state.zones.zone_objects(ZoneType::Hand, owner);
        if self.shares_information(viewer, owner)
            || self.inspects_zone(viewer, owner, ZoneType::Hand)
        {
            return hand.to_vec();
        }
        let Some(suspended) = &self.state.suspended_decision else {
            return Vec::new();
        };
        let mut exposed = self.pending_public_entries();
        for decision in suspended.decisions() {
            if !self.shares_information(viewer, decision.player()) {
                continue;
            }
            if matches!(decision, Decision::DiscardFromRevealedHand { owner: revealed, .. } if *revealed == owner)
            {
                exposed.extend(self.revealed_hand_objects(decision));
            } else {
                exposed.extend(decision.revealed_objects());
            }
        }
        exposed.retain(|object| hand.contains(*object));
        exposed.sort_unstable();
        exposed.dedup();
        exposed
    }

    /// Exact library objects visible now. Remembered positions provide a
    /// definition, while a current inspection exposes the object itself.
    pub(crate) fn exposed_library(&self, viewer: PlayerId, owner: PlayerId) -> Vec<ObjectId> {
        let library = self.state.zones.zone_objects(ZoneType::Library, owner);
        if self.inspects_zone(viewer, owner, ZoneType::Library) {
            let mut exposed = library.to_vec();
            exposed.sort_unstable();
            return exposed;
        }

        let mut exposed = Vec::new();
        if self.sees_library_top(viewer, owner) {
            exposed.extend(library.last().copied());
        }
        if let Some(suspended) = &self.state.suspended_decision {
            exposed.extend(self.pending_public_entries());
            for decision in suspended.decisions() {
                if self.shares_information(viewer, decision.player()) {
                    exposed.extend(decision.revealed_objects());
                    if matches!(decision, Decision::SearchDistinctNames { .. }) {
                        exposed.extend(self.distinct_name_search_objects(decision));
                    }
                }
                if let Some((inspector, objects)) = decision.library_inspection() {
                    if self.shares_information(viewer, inspector) {
                        exposed.extend(objects);
                    }
                }
            }
            exposed.retain(|object| library.contains(*object));
        }
        exposed.sort_unstable();
        exposed.dedup();
        exposed
    }

    pub(super) fn hidden_manifests(
        &self,
        owner: PlayerId,
        viewer: PlayerId,
    ) -> impl Iterator<Item = ObjectId> + '_ {
        (0..self.state.players.len()).flat_map(move |seat| {
            self.iter_battlefield_including_phased_out(PlayerId(seat))
                .filter_map(move |id| {
                    let permanent = self.state.permanents[id].as_ref()?;
                    let object = permanent.object;
                    (self.state[object].is_face_down()
                        && self.state[object].owner == owner
                        && self
                            .observed_permanent_definition(viewer, permanent)
                            .is_none())
                    .then_some(object)
                })
        })
    }

    fn hidden_slots(&self, owner: PlayerId, viewer: PlayerId, pinned: &[ObjectId]) -> HiddenSlots {
        let unpinned = |object: &ObjectId| pinned.binary_search(object).is_err();
        let (foretold, face_down_exile) = self
            .hidden_face_down_exile(owner, viewer)
            .into_iter()
            .filter(unpinned)
            .partition(|object| self.is_foretold(*object));
        HiddenSlots {
            foretold,
            face_down_exile,
            manifests: self
                .hidden_manifests(owner, viewer)
                .filter(unpinned)
                .collect(),
        }
    }

    /// Back the manifests in battlefield order and return where displaced
    /// printings went so pending zone assignments can follow them.
    fn replace_manifest_backings(
        &mut self,
        owner: PlayerId,
        slots: &[ObjectId],
        chosen: &[ObjectId],
    ) -> BTreeMap<ObjectId, ObjectId> {
        assert_eq!(chosen.len(), slots.len(), "one printing per hidden slot");

        // Displaced printings complete the permutation by filling the vacated slots.
        let displaced = slots.iter().filter(|slot| !chosen.contains(slot)).copied();
        let vacated = chosen.iter().filter(|slot| !slots.contains(slot)).copied();
        let mapping: BTreeMap<_, _> = displaced.zip(vacated).collect();
        let assignments: Vec<_> = chosen
            .iter()
            .zip(slots)
            .chain(mapping.iter())
            .filter(|(from, to)| from != to)
            .map(|(from, to)| {
                let (id, row) = self.state[*from].retained_definition();
                (*from, *to, id, row.clone())
            })
            .collect();
        // The permutation can cycle through several manifests. Swap the
        // destinations whose incoming printings belong to the other roster.
        let sideboard = &self.state.players[owner.0].sideboard;
        let mut into_main = Vec::new();
        let mut into_sideboard = Vec::new();
        for &(from, to, ..) in &assignments {
            let source = self.state.card_of(from).expect("sampled physical card");
            let target = self.state.card_of(to).expect("sampled physical card");
            match (
                sideboard.contains(&source),
                sideboard.iter().position(|&id| id == target),
            ) {
                (false, Some(index)) => into_main.push(index),
                (true, None) => into_sideboard.push(target),
                _ => {}
            }
        }
        for (index, card) in into_main.into_iter().zip(into_sideboard) {
            let player = &mut self.state.players[owner.0];
            let main = player
                .deck
                .iter_mut()
                .find(|id| **id == card)
                .expect("main-deck card");
            std::mem::swap(main, &mut player.sideboard[index]);
        }
        for (_, to, id, row) in assignments {
            self.assign_sampled_printing(to, id, row);
        }
        mapping
    }

    pub(crate) fn assign_sampled_printing(
        &mut self,
        object: ObjectId,
        id: CardDefId,
        row: std::sync::Arc<crate::state::card::PrintedCharacteristics>,
    ) {
        let card = self
            .state
            .objects
            .card_id(object)
            .expect("sampled physical card");
        self.state
            .entry_object_mut(object)
            .assign_hidden_printing(id, row);
        self.state.cards.assign_printing(card, id);
    }

    /// Capture current membership once. Re-capturing Remembered preserves its
    /// original knowledge, while Moved starts from the new incarnation/zone.
    pub(crate) fn capture_bindings(
        &self,
        what: &ObjectSelector,
        frame: &EffectFrame,
    ) -> Vec<ObjectBinding> {
        self.select(what, frame)
            .into_iter()
            .map(|object| {
                if let Some(binding) = frame
                    .remembered
                    .iter()
                    .find(|binding| binding.object == object)
                {
                    let mut binding = binding.clone();
                    for viewer in [PlayerId(0), PlayerId(1)] {
                        binding.known_to[viewer.0] |= self.sees_printing(object, viewer);
                    }
                    return binding;
                }
                let zone = self.state.zones.zone_of(object);
                let selection = zone
                    .filter(|zone| matches!(zone, ZoneType::Hand | ZoneType::Library))
                    .map(|zone| ZoneSelection {
                        owner: self.state[object].owner,
                        zone,
                        predicate: frame
                            .selected_from
                            .as_ref()
                            .filter(|source| {
                                frame.selected.contains(&object)
                                    && source.zone == zone
                                    && self.object_matches_predicate(
                                        object,
                                        &source.predicate,
                                        Asker::Frame(frame),
                                    )
                            })
                            // The binding outlives the asking frame, so it
                            // keeps the comparison its source made.
                            .map(|source| {
                                self.resolved_predicate(&source.predicate, Asker::Frame(frame))
                            })
                            .unwrap_or_default(),
                    });
                ObjectBinding {
                    object,
                    selection,
                    known_to: [PlayerId(0), PlayerId(1)].map(|viewer| {
                        self.sees_printing(object, viewer)
                            || frame.selected_from.as_ref().is_some_and(|source| {
                                self.shares_information(viewer, source.owner)
                                    && frame.selected.contains(&object)
                            })
                    }),
                }
            })
            .collect()
    }

    fn inspection_slots(
        &self,
        viewer: PlayerId,
        groups: &[InspectedGroup],
        pinned: &[ObjectId],
    ) -> BTreeMap<ObjectId, Vec<InspectionSlot>> {
        let mut slots: BTreeMap<ObjectId, Vec<InspectionSlot>> = BTreeMap::new();
        let Some(suspended) = &self.state.suspended_decision else {
            return slots;
        };
        for decision in suspended.decisions() {
            if let Some((owner, objects)) = decision.library_inspection() {
                if !self.shares_information(viewer, owner) {
                    let facts = self.library_facts(owner, viewer);
                    // OrderLibrary's inspection stays in its original places
                    // while choices record the new order.
                    for (position, object) in
                        self.library_from_top(owner).take(objects.len()).enumerate()
                    {
                        slots.entry(object).or_default().push(InspectionSlot {
                            owner,
                            positions: 0..objects.len(),
                            definition: facts.get(&position).copied(),
                        });
                    }
                }
            }
        }
        // An inspection whose entrants wait on an entry choice keeps the
        // entrants and the rest bound jointly to the inspected positions.
        for group in groups {
            let order = evidence_order(self, group.owner, groups, pinned);
            for (object, definition) in order.iter().zip(&group.facts) {
                slots.entry(*object).or_default().push(InspectionSlot {
                    owner: group.owner,
                    positions: 0..group.objects.len(),
                    definition: *definition,
                });
            }
        }
        let mut library_facts = [None, None];
        for batch in self.pending_batches() {
            // Top departures commit in proposal order. Count exposed movers
            // too, since each consumes one rank before the next move.
            let mut top_ranks = [0; 2];
            for (object, zone, _, entry) in batch.pending_movers() {
                if zone == ZoneType::Library && entry.library_top_departure {
                    let Ok(record) = self.state.object(object) else {
                        continue;
                    };
                    let owner = record.owner;
                    let rank = &mut top_ranks[owner.0];
                    let facts = library_facts[owner.0]
                        .get_or_insert_with(|| self.library_facts(owner, viewer));
                    slots.entry(object).or_default().push(InspectionSlot {
                        owner,
                        positions: *rank..*rank + 1,
                        definition: facts.get(rank).copied(),
                    });
                    *rank += 1;
                }
            }
        }
        slots
    }

    /// Every [`InspectedGroup`] of the continuation. Only libraries hidden
    /// from `viewer` are sampled.
    fn inspected_groups(&self, viewer: PlayerId) -> Vec<InspectedGroup> {
        let Some(suspended) = &self.state.suspended_decision else {
            return Vec::new();
        };
        suspended
            .continuation()
            .into_iter()
            .filter_map(|part| {
                let ResolutionRef::Frame(frame) = part else {
                    return None;
                };
                let FrameCompletion::LibraryBottom {
                    player, objects, ..
                } = &frame.completion
                else {
                    return None;
                };
                let owner = *player;
                if self.shares_information(viewer, owner)
                    || self.inspects_zone(viewer, owner, ZoneType::Library)
                {
                    return None;
                }
                let entrants = frame.batch.iter().flat_map(|batch| {
                    batch
                        .pending_movers()
                        .filter(|(_, zone, ..)| *zone == ZoneType::Library)
                        .map(|(object, ..)| object)
                });
                let members: Vec<_> = entrants.chain(objects.iter().copied()).collect();
                let objects: Vec<_> = self
                    .library_from_top(owner)
                    .take(members.len())
                    .filter(|object| members.contains(object))
                    .collect();
                debug_assert_eq!(
                    objects.len(),
                    members.len(),
                    "the inspected cards stay on top until the entry finishes"
                );
                let facts = self.library_facts(owner, viewer);
                let facts = (0..objects.len())
                    .map(|rank| facts.get(&rank).copied())
                    .collect();
                let revealed_top = objects
                    .first()
                    .copied()
                    .filter(|_| self.sees_library_top(viewer, owner));
                Some(InspectedGroup {
                    owner,
                    objects,
                    facts,
                    revealed_top,
                })
            })
            .collect()
    }

    /// `owner`'s library from the top as `viewer`'s evidence places it
    /// (`evidence_order`), read at a root.
    pub(crate) fn library_evidence_order(
        &self,
        owner: PlayerId,
        viewer: PlayerId,
    ) -> Vec<ObjectId> {
        let groups = self.inspected_groups(viewer);
        if groups.is_empty() {
            return self.library_from_top(owner).collect();
        }
        evidence_order(self, owner, &groups, &self.pinned_objects(viewer))
    }

    fn inspection_slot_matches(
        &self,
        inspection: &InspectionSlot,
        zone: ZoneType,
        object: ObjectId,
        known_position: Option<usize>,
    ) -> bool {
        if zone != ZoneType::Library {
            return false;
        }
        if known_position.is_some_and(|position| !inspection.positions.contains(&position)) {
            return false;
        }
        inspection
            .definition
            .is_none_or(|definition| self.state[object].retained_base().0 == definition)
    }

    /// Every retained capture: trigger occurrences first, then the frames of
    /// the suspended continuation, outermost first.
    pub(crate) fn captured_bindings(&self) -> impl Iterator<Item = &ObjectBinding> {
        let frames = self.state.suspended_decision.iter().flat_map(|suspended| {
            suspended
                .continuation()
                .into_iter()
                .filter_map(|part| match part {
                    ResolutionRef::Frame(frame) => Some(&frame.remembered),
                    ResolutionRef::Decision(_) => None,
                })
        });
        self.state.trigger_bindings().chain(frames.flatten())
    }

    /// Still-live captures whose exact subject is known to this viewer.
    pub(crate) fn known_captures(&self, viewer: PlayerId) -> impl Iterator<Item = ObjectId> + '_ {
        self.captured_bindings()
            .filter(move |binding| {
                binding.known_to[viewer.0]
                    && self.state.live(binding.object) == Some(binding.object)
            })
            .map(|binding| binding.object)
    }

    /// Exact objects already known to this viewer must not be exchanged for a
    /// same-definition copy. Departed incarnations impose no current-zone slot.
    pub(crate) fn pinned_objects(&self, viewer: PlayerId) -> Vec<ObjectId> {
        let mut pinned = self.pending_public_entries();
        pinned.extend(self.known_captures(viewer));
        if self.state.suspended_decision.is_some() {
            pinned.extend(self.exposed_opponent_hand(viewer));
        }
        for owner in [viewer, PlayerId(1 - viewer.0)] {
            pinned.extend(self.exposed_library(viewer, owner));
        }
        pinned.sort_unstable();
        pinned.dedup();
        pinned
    }

    /// `owner`'s cards that `viewer` cannot see: the library, face-down
    /// exile, hidden manifests and, for an opponent, the hand including known
    /// cards. Pinned library cards stay in place. Face-down objects contribute
    /// their retained printings.
    pub fn unseen_objects(&self, owner: PlayerId, viewer: PlayerId) -> Vec<ObjectId> {
        unseen_objects(self, owner, viewer, &self.pinned_objects(viewer))
    }

    /// The event batches of the suspended continuation, outermost first.
    fn pending_batches(&self) -> impl Iterator<Item = &EventBatch> {
        self.state
            .suspended_decision
            .iter()
            .flat_map(|suspended| suspended.continuation())
            .filter_map(|part| match part {
                ResolutionRef::Frame(frame) => frame.batch.as_ref(),
                ResolutionRef::Decision(_) => None,
            })
    }

    /// Prospective face-up battlefield entries are public even while their
    /// move awaits replacement choices. Neither sampler may exchange their
    /// exact objects.
    pub(crate) fn pending_public_entries(&self) -> Vec<ObjectId> {
        let entries = self.pending_batches().flat_map(EventBatch::public_entries);
        self.live_sorted(entries)
    }

    /// Every object a pending move holds, hidden or not: the authoritative
    /// game must keep each in place until its batch commits.
    pub(crate) fn pending_movers(&self) -> Vec<ObjectId> {
        let movers = self
            .pending_batches()
            .flat_map(|batch| batch.pending_movers().map(|(object, ..)| object));
        self.live_sorted(movers)
    }

    fn live_sorted(&self, objects: impl Iterator<Item = ObjectId>) -> Vec<ObjectId> {
        let mut objects: Vec<_> = objects
            .filter(|object| self.state.live(*object).is_some())
            .collect();
        objects.sort_unstable();
        objects.dedup();
        objects
    }

    /// Read every retained commitment for `viewer` from this root. Slots are
    /// collected before any hidden-zone reassignment; known exact captures are
    /// pinned rather than slotted, even when another owner holds an unknown
    /// alias of the same capture.
    pub(crate) fn hidden_commitments(&self, viewer: PlayerId) -> HiddenCommitments {
        let pinned = self.pinned_objects(viewer);
        let mut slots = BTreeMap::<ObjectId, RetainedSlot>::new();
        let mut minimums = Vec::new();
        let mut retain = |source: &Option<ZoneSelection>,
                          ability_source: Option<ObjectId>,
                          selected: &[ObjectId]| {
            let Some(source) = source
                .as_ref()
                .filter(|source| hidden_from(self, source, viewer))
            else {
                return;
            };
            let source = Retained {
                selection: source.clone(),
                ability_source,
            };
            for object in selected {
                // Moved selections keep their old identity and no longer
                // bind a hidden source slot. Public results must never be sampled.
                if pinned.binary_search(object).is_err()
                    && matches!(
                        self.state.zones.zone_of(*object),
                        Some(ZoneType::Hand | ZoneType::Library)
                    )
                {
                    // Inherited child bindings repeat the same constraint;
                    // retain each requirement once for the shared assignment.
                    slots.entry(*object).or_default().require(&source);
                }
            }
        };
        if let Some(suspended) = &self.state.suspended_decision {
            // Each decision follows the frame that asked it.
            let mut asking = None;
            for part in suspended.continuation() {
                match part {
                    ResolutionRef::Frame(frame) => {
                        asking = frame.source();
                        retain(&frame.selected_from, asking, &frame.selected);
                        // A look-and-select's rest stays in its owner's
                        // library until it is put on the bottom.
                        if let FrameCompletion::LibraryBottom {
                            player, objects, ..
                        } = &frame.completion
                        {
                            retain(
                                &Some(zone_selection(*player, ZoneType::Library)),
                                None,
                                objects,
                            );
                        }
                    }
                    // Picks wait in their zone until the choosing ends; a
                    // deal must keep each one an eligible pick of that zone.
                    ResolutionRef::Decision(Decision::Discard {
                        player, selected, ..
                    }) => retain(
                        &Some(zone_selection(*player, ZoneType::Hand)),
                        None,
                        selected,
                    ),
                    ResolutionRef::Decision(Decision::LookAndSelect {
                        player,
                        predicate,
                        selected,
                        ..
                    }) => retain(
                        &Some(ZoneSelection {
                            owner: *player,
                            zone: ZoneType::Library,
                            predicate: predicate.clone(),
                        }),
                        asking,
                        selected,
                    ),
                    ResolutionRef::Decision(Decision::SearchNamed {
                        owner,
                        name,
                        picked,
                        ..
                    }) => {
                        for pick in picked {
                            let Some(zone) = self.state.zones.zone_of(*pick) else {
                                continue;
                            };
                            let named = ZoneSelection {
                                owner: *owner,
                                zone,
                                predicate: CardPredicate {
                                    named: Some(name.clone()),
                                    ..Default::default()
                                },
                            };
                            retain(&Some(named), None, std::slice::from_ref(pick));
                        }
                    }
                    ResolutionRef::Decision(Decision::SelectCards {
                        from,
                        selected,
                        min,
                        ..
                    }) => {
                        retain(from, asking, selected);
                        if let Some(source) = from {
                            minimums.push(SelectionMinimum {
                                source: Retained {
                                    selection: source.clone(),
                                    ability_source: asking,
                                },
                                min: *min,
                                hidden: hidden_from(self, source, viewer)
                                    && !self.inspects_zone(viewer, source.owner, source.zone),
                            });
                        }
                    }
                    ResolutionRef::Decision(_) => {}
                }
            }
            for decision in suspended.decisions() {
                let Some((owner, object_ids)) = decision.library_inspection() else {
                    continue;
                };
                let source = Some(zone_selection(owner, ZoneType::Library));
                let objects: Vec<_> = object_ids
                    .iter()
                    .filter_map(|object_id| self.state.live(*object_id))
                    .collect();
                retain(&source, None, &objects);
                // A private LookAndSelect can decline when no card qualifies.
                // The inspection's positions survive without a match quota.
            }
        }
        for binding in self.captured_bindings() {
            retain(
                &binding.selection,
                None,
                std::slice::from_ref(&binding.object),
            );
        }
        // A hidden pending move retains its source zone. A top departure also
        // retains its rank, as recorded in inspection_slots.
        for batch in self.pending_batches() {
            for (object, zone, ..) in batch.pending_movers() {
                if !matches!(zone, ZoneType::Hand | ZoneType::Library)
                    || pinned.binary_search(&object).is_ok()
                    || self.state.zones.zone_of(object) != Some(zone)
                {
                    continue;
                }
                let owner = self.state[object].owner;
                if zone == ZoneType::Hand && self.shares_information(viewer, owner) {
                    continue;
                }
                slots
                    .entry(object)
                    .or_default()
                    .require(&Retained::any(zone_selection(owner, zone)));
            }
        }
        let inspected_groups = self.inspected_groups(viewer);
        let inspections = self.inspection_slots(viewer, &inspected_groups, &pinned);
        HiddenCommitments {
            viewer,
            pinned,
            slots,
            minimums,
            inspections,
            inspected_groups,
        }
    }

    /// Exact ordered face-down exile and manifest fills that leave the selected
    /// subsets realizable. Unlike a feasibility-only filter, this removes the
    /// mass of impossible hidden-slot assignments within an otherwise
    /// compatible hand-count world. With manifests the measure also counts
    /// their ordered fills, a factor shared by every world of one space.
    pub(crate) fn selection_hidden_weight(
        &self,
        slots: &HiddenSlots,
        commitments: &HiddenCommitments,
        hand: &BTreeMap<String, u32>,
    ) -> u128 {
        self.selection_hidden_allocations(commitments, hand, slots)
            .iter()
            .map(|allocation| allocation.ways)
            .sum()
    }

    /// Draw an ordered fill compatible with retained selections. The
    /// shuffled pool retains only the library cards when the draw succeeds.
    pub(crate) fn draw_constrained_hidden_slots(
        &self,
        slots: &HiddenSlots,
        commitments: &HiddenCommitments,
        hand: &BTreeMap<String, u32>,
        pool: &mut Vec<ObjectId>,
        rng: &mut ChaCha8Rng,
    ) -> Option<HiddenSlots> {
        let allocations = self.selection_hidden_allocations(commitments, hand, slots);
        let total: u128 = allocations.iter().map(|allocation| allocation.ways).sum();
        if total == 0 {
            return None;
        }
        let mut draw = rng.gen_range(0..total);
        let allocation = allocations
            .into_iter()
            .find(|allocation| {
                if draw < allocation.ways {
                    true
                } else {
                    draw -= allocation.ways;
                    false
                }
            })
            .expect("draw is within the compatible measure");
        // The pool is shuffled, so each name's first copies are a uniform
        // choice of its physical cards.
        let mut take = |mut counts: BTreeMap<String, u32>| {
            let mut chosen: Vec<_> = pool
                .extract_if(.., |object| {
                    let name = &self.state[*object].retained_base().1.name;
                    if let Some(count) = counts.get_mut(name).filter(|count| **count > 0) {
                        *count -= 1;
                        return true;
                    }
                    false
                })
                .collect();
            debug_assert!(counts.values().all(|count| *count == 0));
            chosen.shuffle(rng);
            chosen
        };
        let foretold = take(allocation.foretold);
        let mut manifests = take(allocation.unrestricted);
        if slots.len() > 0 {
            // Name-based removal can bias the remaining library order.
            pool.shuffle(rng);
        }
        let face_down_exile = manifests.split_off(slots.manifests.len());
        Some(HiddenSlots {
            foretold,
            face_down_exile,
            manifests,
        })
    }

    fn selection_hidden_allocations(
        &self,
        commitments: &HiddenCommitments,
        hand: &BTreeMap<String, u32>,
        hidden: &HiddenSlots,
    ) -> Vec<HiddenAllocation> {
        let owner = PlayerId(1 - commitments.viewer.0);
        let mut pool = BTreeMap::<String, Vec<ObjectId>>::new();
        let mut unseen = commitments.unseen_objects(self, owner);
        let original = unseen.clone();
        let Some(reserved) =
            self.reserve_library_facts(owner, commitments.viewer, &mut unseen, commitments)
        else {
            return Vec::new();
        };
        let inspections = &commitments.inspections;
        for object in unseen {
            pool.entry(self.state[object].retained_base().1.name.clone())
                .or_default()
                .push(object);
        }
        if hand
            .iter()
            .any(|(name, count)| *count as usize > pool.get(name).map_or(0, Vec::len))
        {
            return Vec::new();
        }
        let bearers: Vec<_> = pool
            .iter()
            .filter(|(_, objects)| {
                self.state[objects[0]]
                    .retained_base()
                    .1
                    .foretell()
                    .is_some()
            })
            .map(|(name, objects)| {
                (
                    name.clone(),
                    objects.len() as u32 - hand.get(name).copied().unwrap_or(0),
                )
            })
            .collect();
        let foretold = hidden.foretold.len() as u32;
        let unrestricted = (hidden.face_down_exile.len() + hidden.manifests.len()) as u32;
        let mut foretold_fills = Vec::new();
        enumerate_names(
            &bearers,
            foretold,
            1,
            &mut BTreeMap::new(),
            &mut foretold_fills,
        );
        // Other hidden exile slots and manifests take any remaining printing.
        let mut allocations = Vec::new();
        for (foretold, ways) in foretold_fills {
            let residual: Vec<_> = pool
                .iter()
                .map(|(name, objects)| {
                    let used = hand.get(name).copied().unwrap_or(0)
                        + foretold.get(name).copied().unwrap_or(0);
                    (name.clone(), objects.len() as u32 - used)
                })
                .collect();
            let mut unrestricted_fills = Vec::new();
            enumerate_names(
                &residual,
                unrestricted,
                ways,
                &mut BTreeMap::new(),
                &mut unrestricted_fills,
            );
            allocations.extend(unrestricted_fills.into_iter().map(|(unrestricted, ways)| {
                HiddenAllocation {
                    foretold: foretold.clone(),
                    unrestricted,
                    ways,
                }
            }));
        }
        let factorial = |n: u32| (1..=n).map(u128::from).product::<u128>();
        let orders = factorial(foretold) * factorial(unrestricted);
        allocations.retain_mut(|allocation| {
            let mut slots = Vec::new();
            for (name, objects) in &pool {
                let in_hand = hand.get(name).copied().unwrap_or(0) as usize;
                let hidden_fill = (allocation.foretold.get(name).copied().unwrap_or(0)
                    + allocation.unrestricted.get(name).copied().unwrap_or(0))
                    as usize;
                let pinned_hand = objects
                    .iter()
                    .filter(|object| {
                        self.state.zones.contains(**object, ZoneType::Hand, owner)
                            && commitments.pins(**object)
                    })
                    .count();
                for index in pinned_hand..objects.len() - hidden_fill {
                    slots.push((
                        if index < in_hand {
                            ZoneType::Hand
                        } else {
                            ZoneType::Library
                        },
                        objects[0],
                        None,
                    ));
                }
            }
            slots.extend(
                reserved
                    .iter()
                    .filter(|(_, object)| original.contains(object))
                    .map(|(position, object)| (ZoneType::Library, *object, Some(*position))),
            );
            let candidates: Vec<Vec<usize>> = commitments
                .slots_for(owner)
                .map(|(old, requirement)| {
                    slots
                        .iter()
                        .enumerate()
                        .filter(|(_, (zone, object, position))| {
                            inspections.get(old).is_none_or(|conditions| {
                                conditions.iter().all(|condition| {
                                    self.inspection_slot_matches(
                                        condition, *zone, *object, *position,
                                    )
                                })
                            }) && requirement.allows(self, owner, *zone, *object)
                        })
                        .map(|(index, _)| index)
                        .collect()
                })
                .collect();
            for minimum in commitments.hidden_minimums(owner) {
                let source = &minimum.source.selection;
                let matching = slots
                    .iter()
                    .filter(|(zone, object, _)| {
                        source.zone == *zone
                            && self.printing_matches_predicate(
                                *object,
                                &source.predicate,
                                minimum.source.asker(),
                            )
                    })
                    .count();
                let pinned_matching = commitments
                    .pinned
                    .iter()
                    .filter(|object| {
                        self.state.zones.contains(**object, source.zone, owner)
                            && self.printing_matches_predicate(
                                **object,
                                &source.predicate,
                                Asker::SourceNotKept,
                            )
                    })
                    .count();
                if matching + pinned_matching < minimum.min {
                    return false;
                }
            }
            allocation.ways *= orders;
            complete_assignment(&candidates).is_some()
        });
        allocations
    }

    /// Check feasibility after the proposed deck has replaced the unseen
    /// printings. The witnesses may move between zones, so testing just the
    /// provisional deal (or one hand's count vector) cannot prove a rejection.
    pub(crate) fn hidden_commitments_feasible(&self, commitments: &HiddenCommitments) -> bool {
        if !commitments.constrains_opponent() {
            return true;
        }
        let viewer = commitments.viewer;
        let owner = PlayerId(1 - viewer.0);
        let hand = self.state.zones.zone_objects(ZoneType::Hand, owner);
        let library = commitments.evidence_order(self, owner);
        let mut pool = commitments.unseen_objects(self, owner);
        pool.extend(
            library
                .iter()
                .copied()
                .filter(|object| commitments.pins(*object)),
        );
        let free: Vec<_> = pool
            .iter()
            .copied()
            .filter(|object| !commitments.pins(*object))
            .collect();
        let mut slots = Vec::with_capacity(pool.len());
        let mut hand_minima = self.state.players[owner.0].known_hand.clone();
        for object in hand
            .iter()
            .copied()
            .filter(|object| commitments.pins(*object))
        {
            if let Some(count) = hand_minima.get_mut(&self.state[object].retained_base().0) {
                *count = count.saturating_sub(1);
            }
            slots.push(DealSlot {
                zone: ZoneType::Hand,
                rank: None,
                eligible: vec![object],
            });
        }
        for (definition, count) in hand_minima {
            let eligible: Vec<_> = free
                .iter()
                .copied()
                .filter(|object| self.state[*object].retained_base().0 == definition)
                .collect();
            for _ in 0..count {
                slots.push(DealSlot {
                    zone: ZoneType::Hand,
                    rank: None,
                    eligible: eligible.clone(),
                });
            }
        }
        if slots.len() > hand.len() {
            return false;
        }
        while slots.len() < hand.len() {
            slots.push(DealSlot {
                zone: ZoneType::Hand,
                rank: None,
                eligible: free.clone(),
            });
        }

        let library_facts = self.library_deal_facts(owner, viewer);
        let inspected = self.inspects_zone(viewer, owner, ZoneType::Library);
        for (rank, &original) in library.iter().enumerate() {
            let eligible = match library_facts.get(&rank) {
                _ if inspected => vec![original],
                Some(_) if commitments.pins(original) => vec![original],
                Some(definition) => free
                    .iter()
                    .copied()
                    .filter(|object| self.state[*object].retained_base().0 == *definition)
                    .collect(),
                None => pool
                    .iter()
                    .copied()
                    .filter(|object| {
                        !commitments.pins(*object)
                            || self.state.zones.contains(*object, ZoneType::Library, owner)
                    })
                    .collect(),
            };
            slots.push(DealSlot {
                zone: ZoneType::Library,
                rank: Some(rank),
                eligible,
            });
        }

        let foretold = commitments.hidden_slots(self, owner).foretold.len();
        if slots.len() + foretold > pool.len() {
            return false;
        }
        let bearers: Vec<_> = free
            .iter()
            .copied()
            .filter(|object| self.state[*object].retained_base().1.foretell().is_some())
            .collect();
        for _ in 0..foretold {
            slots.push(DealSlot {
                zone: ZoneType::Exile,
                rank: None,
                eligible: bearers.clone(),
            });
        }
        // Remaining exile and manifest slots accept every unpinned printing.
        while slots.len() < pool.len() {
            slots.push(DealSlot {
                zone: ZoneType::Exile,
                rank: None,
                eligible: free.clone(),
            });
        }

        let inspections = &commitments.inspections;
        let mut requirements: Vec<_> = commitments
            .slots_for(owner)
            .map(|(old, requirement)| {
                let zone = requirement.selections[0].selection.zone;
                let conditions = inspections.get(old).map_or(&[][..], Vec::as_slice);
                let mut witnesses: Vec<_> = free
                    .iter()
                    .copied()
                    .filter(|object| {
                        requirement.allows(self, owner, zone, *object)
                            && conditions.iter().all(|condition| {
                                self.inspection_slot_matches(condition, zone, *object, None)
                            })
                    })
                    .collect();
                witnesses.sort_unstable();
                let positions = slots
                    .iter()
                    .map(|slot| {
                        slot.zone == zone
                            && conditions.iter().all(|condition| {
                                slot.rank
                                    .is_some_and(|rank| condition.positions.contains(&rank))
                            })
                    })
                    .collect();
                DealRequirement {
                    witnesses,
                    positions,
                }
            })
            .collect();
        requirements.sort_by_key(|requirement| requirement.witnesses.len());
        let minimums: Vec<_> = commitments.hidden_minimums(owner).collect();
        let zones: Vec<_> = slots.iter().map(|slot| slot.zone).collect();
        let mut choices: Vec<_> = slots.into_iter().map(|slot| slot.eligible).collect();
        match_retained_deal(
            self,
            &zones,
            &minimums,
            &requirements,
            &mut choices,
            &mut vec![false; pool.len()],
        )
    }

    /// Give every retained commitment its exact object in this dealt world and
    /// preserve inspected library domains. False means the deal cannot
    /// honor earlier choices: the caller rejects the world; neither selected
    /// counts nor public commitments are truncated.
    pub(crate) fn rebind_commitments(
        &mut self,
        commitments: &HiddenCommitments,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        if commitments.minimums.iter().any(|minimum| {
            let source = &minimum.source.selection;
            self.state
                .zones
                .zone_objects(source.zone, source.owner)
                .iter()
                .filter(|object_id| {
                    self.object_matches_predicate(
                        **object_id,
                        &source.predicate,
                        minimum.source.asker(),
                    )
                })
                .count()
                < minimum.min
        }) {
            return false;
        }
        let inspections = &commitments.inspections;
        let old: Vec<_> = commitments.slots.keys().copied().collect();
        let mut candidates = Vec::with_capacity(old.len());
        for (old, requirement) in &commitments.slots {
            let source = &requirement.selections[0].selection;
            let mut eligible: Vec<_> = self
                .state
                .zones
                .zone_objects(source.zone, source.owner)
                .iter()
                .copied()
                .filter(|object_id| requirement.allows(self, source.owner, source.zone, *object_id))
                .filter(|object| {
                    inspections.get(old).is_none_or(|conditions| {
                        conditions.iter().all(|condition| {
                            let position = self
                                .library_from_top(condition.owner)
                                .position(|candidate| candidate == *object);
                            self.inspection_slot_matches(condition, source.zone, *object, position)
                        })
                    })
                })
                .filter_map(|object_id| self.state.live(object_id))
                .filter(|object| !commitments.pins(*object))
                .collect();
            eligible.shuffle(rng);
            candidates.push(eligible);
        }
        let Some(assigned) = complete_assignment(&candidates) else {
            return false;
        };
        let rebinding = Rebinding::new(
            commitments,
            assigned
                .into_iter()
                .map(|(object, index)| (old[index], object)),
        );
        rebind(
            self.state
                .trigger_bindings_mut()
                .map(|binding| &mut binding.object),
            &rebinding.objects,
        );
        if let Some(mut suspended) = self.state.suspended_decision_mut().take() {
            self.rebind_suspended_selection(&mut suspended, &rebinding);
            *self.state.suspended_decision_mut() = Some(suspended);
        }
        self.repin_library_inspections(commitments.viewer);
        for group in &commitments.inspected_groups {
            // A random arrangement keeping what the viewer knows of each
            // rank: a revealed top stays, then the shuffled members fill the
            // known ranks, each with the first member of its printing, then
            // the other ranks.
            let mut members: Vec<_> = group
                .objects
                .iter()
                .filter(|object| Some(**object) != group.revealed_top)
                .map(|object| rebinding.objects.get(object).copied().unwrap_or(*object))
                .collect();
            members.shuffle(rng);
            let mut order: Vec<Option<ObjectId>> = vec![None; group.objects.len()];
            order[0] = group.revealed_top;
            for (rank, fact) in group.facts.iter().enumerate() {
                if order[rank].is_some() {
                    continue;
                }
                let Some(definition) = fact else {
                    continue;
                };
                let Some(index) = members
                    .iter()
                    .position(|object| self.state[*object].retained_base().0 == *definition)
                else {
                    return false;
                };
                order[rank] = Some(members.remove(index));
            }
            let mut members = members.into_iter();
            let order: Vec<ObjectId> = order
                .into_iter()
                .map(|slot| {
                    slot.or_else(|| members.next())
                        .expect("one member per rank")
                })
                .collect();
            for object in order.iter().rev() {
                self.state
                    .zones
                    .reposition(ZoneType::Library, group.owner, *object, usize::MAX);
            }
        }
        self.library_knowledge_holds(commitments.viewer)
    }

    fn rebind_suspended_selection(
        &self,
        suspended: &mut SuspendedResolution,
        rebinding: &Rebinding<'_>,
    ) {
        self.rebind_frame_selection(&mut suspended.frame, rebinding);
        self.rebind_decision_selection(&mut suspended.decision, rebinding);
    }

    fn rebind_frame_selection(&self, frame: &mut EffectFrame, rebinding: &Rebinding<'_>) {
        // Eligibility belongs to the joint mapping, not this alias's selector.
        // A selection from Remembered has no zone marker of its own, and a
        // child may remember or otherwise alias a selected exact object.
        let objects = &rebinding.objects;
        if let Some(batch) = &mut frame.batch {
            for pending in &mut batch.events {
                if let ProposedEvent::ZoneMove { object_id, .. } = &mut pending.event {
                    rebind(std::iter::once(object_id), objects);
                }
            }
        }
        rebind(frame.selected.iter_mut(), objects);
        rebind(frame.unselected.iter_mut(), objects);
        rebind(
            frame
                .remembered
                .iter_mut()
                .map(|binding| &mut binding.object),
            objects,
        );
        rebind(frame.moved.iter_mut(), objects);
        rebind(frame.moved_from.iter_mut(), objects);
        rebind(frame.this_way.iter_mut(), objects);
        rebind(frame.created.iter_mut(), objects);
        self.rebind_completion_selection(&mut frame.completion, rebinding);
    }

    fn rebind_completion_selection(
        &self,
        completion: &mut FrameCompletion,
        rebinding: &Rebinding<'_>,
    ) {
        match completion {
            FrameCompletion::Frame(parent) | FrameCompletion::Event { frame: parent, .. } => {
                self.rebind_frame_selection(parent, rebinding)
            }
            FrameCompletion::LibraryBottom { objects, frame, .. } => {
                rebind(objects.iter_mut(), &rebinding.objects);
                self.rebind_frame_selection(frame, rebinding);
            }
            FrameCompletion::Decision(parent)
            | FrameCompletion::DiscardDuringResolution(parent) => {
                self.rebind_suspended_selection(parent, rebinding)
            }
            FrameCompletion::ManaOutput(output) => {
                self.rebind_frame_selection(&mut output.caller, rebinding);
                if let Some(resume) = &mut output.resume {
                    self.rebind_decision_selection(resume, rebinding);
                }
            }
            FrameCompletion::StateBased { next } => {
                self.rebind_completion_selection(next, rebinding)
            }
            _ => {}
        }
    }

    fn rebind_decision_selection(&self, decision: &mut Decision, rebinding: &Rebinding<'_>) {
        match decision {
            Decision::SelectCards {
                from,
                pool,
                candidates,
                selected,
                ..
            } => {
                rebind(selected.iter_mut(), &rebinding.objects);
                if let Some(source) = from.as_ref().filter(|source| {
                    hidden_from(self, source, rebinding.commitments.viewer)
                        && self
                            .state
                            .zones
                            .zone_objects(source.zone, source.owner)
                            .iter()
                            .any(|object| !rebinding.commitments.pins(*object))
                }) {
                    *pool = self
                        .selection_zone_objects(source.owner, source.zone)
                        .into_iter()
                        .filter(|&object| self.state.card_of(object).is_some())
                        .collect();
                    *candidates = pool
                        .iter()
                        .copied()
                        .filter(|&object| {
                            self.object_matches_predicate(
                                object,
                                &source.predicate,
                                Asker::SourceNotKept,
                            )
                        })
                        .collect();
                } else {
                    rebind(pool.iter_mut(), &rebinding.objects);
                    rebind(candidates.iter_mut(), &rebinding.objects);
                }
            }
            Decision::Scry {
                looked,
                remaining,
                top,
                bottom,
                ..
            } => {
                for object_ids in [looked, remaining, top, bottom] {
                    rebind(object_ids.iter_mut(), &rebinding.objects);
                }
            }
            Decision::Surveil {
                looked, graveyard, ..
            } => {
                rebind(looked.iter_mut(), &rebinding.objects);
                rebind(graveyard.iter_mut(), &rebinding.objects);
            }
            Decision::PartitionPiles {
                looked, face_up, ..
            }
            | Decision::ChoosePile {
                looked, face_up, ..
            } => {
                rebind(looked.iter_mut(), &rebinding.objects);
                rebind(face_up.iter_mut(), &rebinding.objects);
            }
            Decision::ManifestDread { looked, .. } => rebind(looked.iter_mut(), &rebinding.objects),
            Decision::LookAndSelect {
                looked, selected, ..
            } => {
                rebind(looked.iter_mut(), &rebinding.objects);
                rebind(selected.iter_mut(), &rebinding.objects);
            }
            Decision::SearchNamed { picked, .. } => rebind(picked.iter_mut(), &rebinding.objects),
            Decision::Discard { selected, .. } => rebind(selected.iter_mut(), &rebinding.objects),
            Decision::CastDuringResolution {
                offer: ResolutionCastOffer::LibraryTop { object },
                ..
            } => rebind(std::iter::once(object), &rebinding.objects),
            Decision::OrderLibrary { object_ids, .. } => {
                rebind(object_ids.iter_mut(), &rebinding.objects)
            }
            Decision::ManaSpend { completion, .. } => {
                if let SpendCompletion::Upfront(parent) = completion.as_mut() {
                    self.rebind_decision_selection(parent, rebinding);
                }
            }
            Decision::ManaUpfront {
                resume: Some(parent),
                ..
            }
            | Decision::ManaChoice {
                resume: Some(parent),
                ..
            } => self.rebind_decision_selection(parent, rebinding),
            _ => {}
        }
    }
}

/// One joint exact-object assignment, also keyed by physical card for the
/// inspected-library decisions that retain cards rather than objects.
struct Rebinding<'a> {
    commitments: &'a HiddenCommitments,
    objects: BTreeMap<ObjectId, ObjectId>,
}

impl<'a> Rebinding<'a> {
    fn new(
        commitments: &'a HiddenCommitments,
        mapping: impl Iterator<Item = (ObjectId, ObjectId)>,
    ) -> Self {
        Self {
            commitments,
            objects: mapping.collect(),
        }
    }
}

fn rebind<'a, K: Copy + Ord + 'a>(
    items: impl Iterator<Item = &'a mut K>,
    mapping: &BTreeMap<K, K>,
) {
    for item in items {
        if let Some(replacement) = mapping.get(item) {
            *item = *replacement;
        }
    }
}

fn match_retained_deal(
    game: &Game,
    zones: &[ZoneType],
    minimums: &[&SelectionMinimum],
    requirements: &[DealRequirement],
    choices: &mut [Vec<ObjectId>],
    claimed: &mut [bool],
) -> bool {
    let Some(assignment) = complete_assignment(choices) else {
        return false;
    };
    let Some((next, remaining)) = requirements.split_first() else {
        return match_deal_minimums(game, zones, minimums, choices, assignment);
    };

    let mut tried: Vec<usize> = Vec::new();
    for (index, &allowed) in next.positions.iter().enumerate() {
        if !allowed
            || claimed[index]
            || tried.iter().any(|&previous| {
                // Ranks with the same remaining obligations are interchangeable.
                zones[previous] == zones[index]
                    && choices[previous] == choices[index]
                    && remaining
                        .iter()
                        .all(|options| options.positions[previous] == options.positions[index])
            })
        {
            continue;
        }
        let eligible: Vec<_> = choices[index]
            .iter()
            .copied()
            .filter(|object| next.witnesses.binary_search(object).is_ok())
            .collect();
        if eligible.is_empty() {
            continue;
        }
        tried.push(index);
        claimed[index] = true;
        let previous = std::mem::replace(&mut choices[index], eligible);
        let fits = match_retained_deal(game, zones, minimums, remaining, choices, claimed);
        choices[index] = previous;
        claimed[index] = false;
        if fits {
            return true;
        }
    }
    false
}

fn match_deal_minimums(
    game: &Game,
    zones: &[ZoneType],
    minimums: &[&SelectionMinimum],
    choices: &mut [Vec<ObjectId>],
    assignment: BTreeMap<ObjectId, usize>,
) -> bool {
    let Some(minimum) = minimums.iter().find(|minimum| {
        assignment
            .iter()
            .filter(|(object, slot)| {
                zones[**slot] == minimum.source.selection.zone
                    && game.printing_matches_predicate(
                        **object,
                        &minimum.source.selection.predicate,
                        minimum.source.asker(),
                    )
            })
            .count()
            < minimum.min
    }) else {
        return true;
    };

    // Any satisfying deal must make at least one of the currently
    // nonmatching slots meet this minimum. Other minima may use that witness.
    let mut tried: Vec<usize> = Vec::new();
    for (object, index) in assignment {
        if zones[index] != minimum.source.selection.zone
            || game.printing_matches_predicate(
                object,
                &minimum.source.selection.predicate,
                minimum.source.asker(),
            )
            || tried
                .iter()
                .any(|&previous| choices[previous] == choices[index])
        {
            continue;
        }
        let eligible: Vec<_> = choices[index]
            .iter()
            .copied()
            .filter(|candidate| {
                game.printing_matches_predicate(
                    *candidate,
                    &minimum.source.selection.predicate,
                    minimum.source.asker(),
                )
            })
            .collect();
        if eligible.is_empty() {
            continue;
        }
        tried.push(index);
        let previous = std::mem::replace(&mut choices[index], eligible);
        let fits = complete_assignment(choices).is_some_and(|assignment| {
            match_deal_minimums(game, zones, minimums, choices, assignment)
        });
        choices[index] = previous;
        if fits {
            return true;
        }
    }
    false
}

// Bipartite matching preserves overlapping predicates without a greedy
// choice rejecting a deal that has a complete assignment. Both count-domain
// admission and exact-object rebinding use this same matching rule.
fn complete_assignment<T: Copy + Ord>(candidates: &[Vec<T>]) -> Option<BTreeMap<T, usize>> {
    let mut assigned = BTreeMap::new();
    for index in 0..candidates.len() {
        if !assign(index, candidates, &mut assigned, &mut Vec::new()) {
            return None;
        }
    }
    Some(assigned)
}

fn assign<T: Copy + Ord>(
    index: usize,
    candidates: &[Vec<T>],
    assigned: &mut BTreeMap<T, usize>,
    seen: &mut Vec<T>,
) -> bool {
    for object in &candidates[index] {
        if seen.contains(object) {
            continue;
        }
        seen.push(*object);
        if assigned
            .get(object)
            .copied()
            .is_none_or(|previous| assign(previous, candidates, assigned, seen))
        {
            assigned.insert(*object, index);
            return true;
        }
    }
    false
}

/// Enumerate name allocations of `remaining` slots, counting physical subsets
/// without enumerating their permutations. Slot order contributes the
/// factorial once, at the caller.
fn enumerate_names(
    names: &[(String, u32)],
    remaining: u32,
    ways: u128,
    counts: &mut BTreeMap<String, u32>,
    out: &mut Vec<(BTreeMap<String, u32>, u128)>,
) {
    let Some(((name, available), rest)) = names.split_first() else {
        if remaining == 0 {
            out.push((counts.clone(), ways));
        }
        return;
    };
    for count in 0..=remaining.min(*available) {
        if count > 0 {
            counts.insert(name.clone(), count);
        }
        enumerate_names(
            rest,
            remaining - count,
            ways * crate::possible_worlds::binom(*available, count),
            counts,
            out,
        );
        counts.remove(name);
    }
}
