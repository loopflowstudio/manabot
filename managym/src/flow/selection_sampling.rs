//! Rebind retained private selections to a sampled world's zone membership.
//!
//! The selected count and predicate are commitments, not disposable offers.
//! `HiddenCommitments` reads every retained commitment from the root once for
//! one viewer. Both samplers deal hidden zones their own way, then apply one
//! exact-object mapping across active decisions, saved callers and captured
//! bindings, so the same selection cannot acquire two meanings on resume.

use std::{collections::BTreeMap, ops::Range};

use rand::{seq::SliceRandom, Rng};
use rand_chacha::ChaCha8Rng;

use crate::{
    flow::{
        decision::{
            Decision, EffectFrame, FrameCompletion, ResolutionRef, SpendCompletion,
            SuspendedResolution,
        },
        game::{Game, GameState},
        proposed_event::{DiscardReplacements, EventBatch, ProposedEvent},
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
}

#[derive(Default)]
struct RetainedSlot {
    selections: Vec<ZoneSelection>,
    discard: Option<DiscardReplacements>,
}

impl RetainedSlot {
    fn allows(&self, game: &Game, owner: PlayerId, zone: ZoneType, object: ObjectId) -> bool {
        self.selections
            .iter()
            .all(|source| matches_slot(game, source, owner, zone, object))
            && self
                .discard
                .as_ref()
                .is_none_or(|discard| discard.allows(game, object))
    }
}

struct SelectionMinimum {
    source: ZoneSelection,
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

fn hidden_from(game: &Game, source: &ZoneSelection, viewer: PlayerId) -> bool {
    matches!(source.zone, ZoneType::Hand | ZoneType::Library)
        && !game.shares_information(viewer, source.owner)
}

/// A hidden slot is judged by the printing its card retains, so a face-down
/// manifest standing for a name in the pool answers as that name.
fn matches_slot(
    game: &Game,
    source: &ZoneSelection,
    owner: PlayerId,
    zone: ZoneType,
    object: ObjectId,
) -> bool {
    source.owner == owner
        && source.zone == zone
        && game.printing_matches_predicate(object, &source.predicate)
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

    pub(crate) fn pins(&self, object: ObjectId) -> bool {
        self.pinned.binary_search(&object).is_ok()
    }

    /// Pinned cards currently in `owner`'s library: they rejoin the sampled
    /// library after the deal instead of entering the unseen pool.
    pub(crate) fn pinned_library_objects(&self, game: &Game, owner: PlayerId) -> Vec<ObjectId> {
        pinned_library_objects(game, owner, &self.pinned)
    }

    /// `owner`'s cards this viewer cannot see; see [`Game::unseen_objects`].
    pub(crate) fn unseen_objects(&self, game: &Game, owner: PlayerId) -> Vec<ObjectId> {
        unseen_objects(game, owner, self.viewer, &self.pinned)
    }
}

fn pinned_library_objects(game: &Game, owner: PlayerId, pinned: &[ObjectId]) -> Vec<ObjectId> {
    pinned
        .iter()
        .copied()
        .filter(|object| game.state.zones.contains(*object, ZoneType::Library, owner))
        .collect()
}

fn unseen_objects(
    game: &Game,
    owner: PlayerId,
    viewer: PlayerId,
    pinned: &[ObjectId],
) -> Vec<ObjectId> {
    let pinned_library = if pinned.is_empty() {
        Vec::new()
    } else {
        pinned_library_objects(game, owner, pinned)
    };
    let zones: &[ZoneType] = if owner == viewer {
        &[ZoneType::Library]
    } else {
        &[ZoneType::Hand, ZoneType::Library]
    };
    let cap: usize = zones
        .iter()
        .map(|&zone| game.state.zones.size(zone, owner))
        .sum();
    let mut objects = Vec::with_capacity(cap);
    for &zone in zones {
        let entries = game.state.zones.zone_objects(zone, owner);
        if pinned_library.is_empty() {
            objects.extend(entries.iter().copied());
        } else {
            objects.extend(
                entries
                    .iter()
                    .copied()
                    .filter(|object| !pinned_library.contains(object)),
            );
        }
    }
    if game.state.zones.size(ZoneType::Exile, owner) > 0 {
        objects.extend(game.hidden_face_down_exile(owner, viewer));
    }
    objects.extend(game.hidden_manifests(owner, viewer));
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
    pub(crate) fn inspects_opponent_zone(
        &self,
        viewer: PlayerId,
        owner: PlayerId,
        zone: ZoneType,
    ) -> bool {
        viewer != owner
            && matches!(zone, ZoneType::Hand | ZoneType::Library)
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

    /// Draw the cards whose printings back `owner`'s hidden manifests from
    /// the shuffled deal `pool`, removing them from it. The first foretell
    /// cards that the exile refill will take are set aside, then the
    /// manifests are a uniform draw from the rest: taking the rest's first
    /// cards would favor non-foretell cards, which precede the set-aside ones.
    /// `None` when too few cards remain.
    pub(crate) fn draw_manifests(
        &self,
        owner: PlayerId,
        viewer: PlayerId,
        pool: &mut Vec<ObjectId>,
        rng: &mut ChaCha8Rng,
    ) -> Option<Vec<ObjectId>> {
        let count = self.hidden_manifests(owner, viewer).count();
        // Without manifests the deal consumes no rng draw here, so manifest-free
        // worlds keep their seeded deals.
        if count == 0 {
            return Some(Vec::new());
        }
        let mut foretold = self.hidden_face_down_counts(owner, viewer).0 as usize;
        let rest: Vec<_> = pool
            .iter()
            .copied()
            .filter(|object| {
                let set_aside =
                    foretold > 0 && self.state[*object].retained_base().1.foretell().is_some();
                foretold -= usize::from(set_aside);
                !set_aside
            })
            .collect();
        if foretold > 0 || rest.len() < count {
            return None;
        }
        let drawn: Vec<_> = rest.choose_multiple(rng, count).copied().collect();
        pool.retain(|object| !drawn.contains(object));
        Some(drawn)
    }

    /// Back `owner`'s hidden battlefield slots with the printings of `chosen`,
    /// one per slot in order, already removed from the deal. Only the backing
    /// changes underneath a target.
    pub(crate) fn fill_manifest_slots(
        &mut self,
        owner: PlayerId,
        viewer: PlayerId,
        chosen: Vec<ObjectId>,
        pool: &mut [ObjectId],
        hand: &mut [ObjectId],
        reserved: &mut [(usize, ObjectId)],
    ) {
        let slots: Vec<_> = self.hidden_manifests(owner, viewer).collect();
        assert_eq!(chosen.len(), slots.len(), "one printing per hidden slot");

        // Complete the permutation: displaced printings go into the vacated
        // hidden slots. Every reference in the pending deal follows its printing.
        let displaced = slots.iter().filter(|slot| !chosen.contains(slot)).copied();
        let vacated = chosen.iter().filter(|slot| !slots.contains(slot)).copied();
        let mapping: BTreeMap<_, _> = displaced.zip(vacated).collect();
        let assignments: Vec<_> = chosen
            .iter()
            .zip(&slots)
            .chain(mapping.iter())
            .filter(|(from, to)| from != to)
            .map(|(from, to)| {
                let (id, row) = self.state[*from].retained_definition();
                (*from, *to, id, row.clone())
            })
            .collect();
        let player = &self.state.players[owner.0];
        let mut roster_moves = Vec::new();
        for &(from, to, ..) in &assignments {
            let source = self.state.card_of(from).expect("sampled physical card");
            let target = self.state.card_of(to).expect("sampled physical card");
            if player.sideboard.contains(&source) != player.sideboard.contains(&target) {
                roster_moves.push((source, target));
            }
        }
        if !roster_moves.is_empty() {
            let player = &mut self.state.players[owner.0];
            for (card, target) in player
                .deck
                .iter_mut()
                .chain(&mut player.sideboard)
                .filter_map(|card| {
                    roster_moves
                        .iter()
                        .find(|(from, _)| from == card)
                        .map(|(_, to)| (card, *to))
                })
            {
                *card = target;
            }
        }
        for (_, to, id, row) in assignments {
            self.assign_sampled_printing(to, id, row);
        }
        rebind(
            pool.iter_mut()
                .chain(hand)
                .chain(reserved.iter_mut().map(|(_, o)| o)),
            &mapping,
        );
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
                        binding.known_to[viewer.0] |=
                            self.visible_reference(object, viewer).object.is_some();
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
                                    && self.object_matches_predicate(object, &source.predicate)
                            })
                            .map(|source| source.predicate.clone())
                            .unwrap_or_default(),
                    });
                ObjectBinding {
                    object,
                    selection,
                    known_to: [PlayerId(0), PlayerId(1)].map(|viewer| {
                        self.visible_reference(object, viewer).object.is_some()
                            || frame.selected_from.as_ref().is_some_and(|source| {
                                self.shares_information(viewer, source.owner)
                                    && frame.selected.contains(&object)
                            })
                    }),
                }
            })
            .collect()
    }

    fn inspection_slots(&self, viewer: PlayerId) -> BTreeMap<ObjectId, Vec<InspectionSlot>> {
        let mut slots: BTreeMap<ObjectId, Vec<InspectionSlot>> = BTreeMap::new();
        let Some(suspended) = &self.state.suspended_decision else {
            return slots;
        };
        for decision in suspended.decisions() {
            if let Some((owner, objects)) = decision.library_inspection() {
                if !self.shares_information(viewer, owner) {
                    let facts = self.library_facts(owner, viewer);
                    for (position, object) in objects.iter().enumerate() {
                        slots.entry(*object).or_default().push(InspectionSlot {
                            owner,
                            positions: 0..objects.len(),
                            definition: facts.get(&position).copied(),
                        });
                    }
                }
            }
            if let Decision::OrderLibrary {
                player,
                object_ids,
                next,
                end,
            } = decision
            {
                if !self.shares_information(viewer, *player) {
                    let size = self.state.zones.size(ZoneType::Library, *player);
                    let facts = self.library_facts(*player, viewer);
                    for (rank, object) in object_ids[..*next].iter().enumerate() {
                        let position = match end {
                            crate::state::ability::LibraryEnd::Top => rank,
                            crate::state::ability::LibraryEnd::Bottom => size - next + rank,
                        };
                        slots.entry(*object).or_default().push(InspectionSlot {
                            owner: *player,
                            positions: position..position + 1,
                            definition: facts.get(&position).copied(),
                        });
                    }
                }
            }
        }
        slots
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

    /// Exact objects already known to this viewer must not be exchanged for a
    /// same-definition copy. Departed incarnations impose no current-zone slot.
    pub(crate) fn pinned_objects(&self, viewer: PlayerId) -> Vec<ObjectId> {
        // A face-down entry's controller may look at it (CR 708.5).
        let mut pinned: Vec<_> = self
            .pending_batches()
            .flat_map(EventBatch::pending_movers)
            .filter(|(object, to, entry)| {
                *to == ZoneType::Battlefield
                    && self.state.live(*object).is_some()
                    && (!entry.is_face_down()
                        || self.shares_information(
                            viewer,
                            entry.controller.unwrap_or(self.state[*object].owner),
                        ))
            })
            .map(|(object, ..)| object)
            .collect();
        pinned.extend(
            self.captured_bindings()
                .filter(|binding| {
                    binding.known_to[viewer.0]
                        && self.state.live(binding.object) == Some(binding.object)
                })
                .map(|binding| binding.object),
        );
        if let Some(suspended) = &self.state.suspended_decision {
            let opponent = PlayerId(1 - viewer.0);
            for zone in [ZoneType::Hand, ZoneType::Library] {
                if self.inspects_opponent_zone(viewer, opponent, zone) {
                    pinned.extend(
                        self.state
                            .zones
                            .zone_objects(zone, opponent)
                            .iter()
                            .copied(),
                    );
                }
            }
            for decision in suspended.decisions() {
                if let Decision::ChoosePile { face_up, .. } = decision {
                    pinned.extend(face_up);
                }
            }
            // The announced spell is public and already committed to its cost.
            // Its hand slot cannot become another sampled card while paying.
            for part in suspended.continuation() {
                if let ResolutionRef::Frame(frame) = part {
                    if let FrameCompletion::DiscardPayment(payment) = &frame.completion {
                        pinned.extend(payment.operation.spell());
                    }
                }
            }
            for (owner, object_ids) in suspended
                .decisions()
                .filter_map(Decision::inspected_library_objects)
            {
                if self.shares_information(viewer, owner) {
                    pinned.extend(
                        object_ids
                            .iter()
                            .filter_map(|object_id| self.state.live(*object_id)),
                    );
                }
            }
        }
        pinned.sort_unstable();
        pinned.dedup();
        pinned
    }

    /// `owner`'s cards that `viewer` cannot see: the library, face-down
    /// exile hidden from `viewer`, and for an opponent also the hand. For an opponent
    /// this is exactly the possible-world pool, including any publicly known
    /// hand cards. Pinned library cards stay in place. Read retained printings for face-down objects.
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
        let mut retain = |source: &Option<ZoneSelection>, selected: &[ObjectId]| {
            let Some(source) = source
                .as_ref()
                .filter(|source| hidden_from(self, source, viewer))
            else {
                return;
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
                    let constraints = &mut slots.entry(*object).or_default().selections;
                    if !constraints.contains(source) {
                        constraints.push(source.clone());
                    }
                }
            }
        };
        if let Some(suspended) = &self.state.suspended_decision {
            for part in suspended.continuation() {
                match part {
                    ResolutionRef::Frame(frame) => retain(&frame.selected_from, &frame.selected),
                    ResolutionRef::Decision(Decision::SelectCards {
                        from,
                        selected,
                        min,
                        ..
                    }) => {
                        retain(from, selected);
                        if let Some(source) = from {
                            minimums.push(SelectionMinimum {
                                source: source.clone(),
                                min: *min,
                                hidden: hidden_from(self, source, viewer)
                                    && !self.inspects_opponent_zone(
                                        viewer,
                                        source.owner,
                                        source.zone,
                                    ),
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
                let source = Some(ZoneSelection {
                    owner,
                    zone: ZoneType::Library,
                    predicate: Default::default(),
                });
                let objects: Vec<_> = object_ids
                    .iter()
                    .filter_map(|object_id| self.state.live(*object_id))
                    .collect();
                retain(&source, &objects);
                if let Decision::OrderLibrary {
                    object_ids, next, ..
                } = decision
                {
                    retain(&source, &object_ids[..*next]);
                }
                // A private LookAndSelect can decline when no card qualifies.
                // The inspection's positions survive without a match quota.
            }
        }
        for binding in self.captured_bindings() {
            retain(&binding.selection, std::slice::from_ref(&binding.object));
        }
        if let Some(suspended) = &self.state.suspended_decision {
            let continuation = suspended.continuation();
            for pair in continuation.windows(2) {
                let ResolutionRef::Frame(frame) = pair[0] else {
                    continue;
                };
                let Some(batch) = &frame.batch else { continue };
                // A replacement choice belongs to the cursor member of this
                // frame, even when another decision is active above it.
                let candidates = match &pair[1] {
                    ResolutionRef::Decision(Decision::OrderReplacement { candidates, .. }) => {
                        candidates.as_slice()
                    }
                    _ => &[],
                };
                for (index, pending) in batch.events.iter().enumerate() {
                    let ProposedEvent::ZoneMove {
                        from: Some(ZoneType::Hand),
                        object_id,
                        entry,
                        ..
                    } = &pending.event
                    else {
                        continue;
                    };
                    let owner = self.state[*object_id].owner;
                    if entry.discard.is_none()
                        || self.shares_information(viewer, owner)
                        || pinned.binary_search(object_id).is_ok()
                    {
                        continue;
                    }
                    let slot = slots.entry(*object_id).or_default();
                    let source = ZoneSelection {
                        owner,
                        zone: ZoneType::Hand,
                        predicate: CardPredicate::default(),
                    };
                    if !slot.selections.contains(&source) {
                        slot.selections.push(source);
                    }
                    if index < batch.cursor || index == batch.cursor && !candidates.is_empty() {
                        slot.discard = Some(DiscardReplacements {
                            pending: pending.clone(),
                            candidates: if index == batch.cursor {
                                candidates.to_vec()
                            } else {
                                Vec::new()
                            },
                        });
                    }
                }
            }
        }
        HiddenCommitments {
            viewer,
            pinned,
            slots,
            minimums,
        }
    }

    /// Exact ordered foretold and manifest fills that leave the selected
    /// subsets realizable. Unlike a feasibility-only filter, this removes the
    /// mass of impossible hidden-slot assignments within an otherwise
    /// compatible hand-count world. With manifests the measure also counts
    /// their ordered fills, a factor shared by every world of one space.
    pub(crate) fn selection_hidden_weight(
        &self,
        commitments: &HiddenCommitments,
        hand: &BTreeMap<String, u32>,
    ) -> u128 {
        self.selection_hidden_allocations(commitments, hand)
            .iter()
            .map(|allocation| allocation.ways)
            .sum()
    }

    /// Draw a compatible ordered fill for hidden exile slots and manifests.
    /// The pool starts with the assigned exile cards, foretold first. The
    /// returned manifest cards are in battlefield slot order.
    pub(crate) fn prepare_selection_hidden_slots(
        &self,
        commitments: &HiddenCommitments,
        hand: &BTreeMap<String, u32>,
        pool: &mut Vec<ObjectId>,
        rng: &mut ChaCha8Rng,
    ) -> Option<Vec<ObjectId>> {
        let allocations = self.selection_hidden_allocations(commitments, hand);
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
        let mut take = |mut counts: BTreeMap<String, u32>, pool: &mut Vec<ObjectId>| {
            let mut chosen = Vec::new();
            pool.retain(|object| {
                let Some(count) = counts.get_mut(&self.state[*object].retained_base().1.name)
                else {
                    return true;
                };
                if *count == 0 {
                    return true;
                }
                *count -= 1;
                chosen.push(*object);
                false
            });
            debug_assert!(counts.values().all(|count| *count == 0));
            chosen.shuffle(rng);
            chosen
        };
        let mut foretold = take(allocation.foretold, pool);
        let unrestricted = take(allocation.unrestricted, pool);
        let manifest_count = self
            .hidden_manifests(PlayerId(1 - commitments.viewer.0), commitments.viewer)
            .count();
        let (manifests, exiled) = unrestricted.split_at(manifest_count);
        foretold.extend_from_slice(exiled);
        foretold.append(pool);
        *pool = foretold;
        Some(manifests.to_vec())
    }

    fn selection_hidden_allocations(
        &self,
        commitments: &HiddenCommitments,
        hand: &BTreeMap<String, u32>,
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
        let inspections = self.inspection_slots(commitments.viewer);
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
        let (foretold, exiled) = self.hidden_face_down_counts(owner, commitments.viewer);
        let manifests = self.hidden_manifests(owner, commitments.viewer).count() as u32;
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
                exiled + manifests,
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
        let orders = factorial(foretold) * factorial(exiled + manifests);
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
                .slots
                .iter()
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
            for minimum in &commitments.minimums {
                let source = &minimum.source;
                if !minimum.hidden
                    || source.owner != owner
                    || !matches!(source.zone, ZoneType::Hand | ZoneType::Library)
                {
                    continue;
                }
                let matching = slots
                    .iter()
                    .filter(|(zone, object, _)| {
                        source.zone == *zone
                            && self.printing_matches_predicate(*object, &source.predicate)
                    })
                    .count();
                let pinned_matching = commitments
                    .pinned
                    .iter()
                    .filter(|object| {
                        self.state.zones.contains(**object, source.zone, owner)
                            && self.printing_matches_predicate(**object, &source.predicate)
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
        if !commitments.constrains() {
            return true;
        }
        let viewer = commitments.viewer;
        let owner = PlayerId(1 - viewer.0);
        let hand = self.state.zones.zone_objects(ZoneType::Hand, owner);
        let library: Vec<_> = self.library_from_top(owner).collect();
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
        let inspected = self.inspects_opponent_zone(viewer, owner, ZoneType::Library);
        for (rank, &original) in library.iter().enumerate() {
            let eligible = match library_facts.get(&rank) {
                _ if inspected => vec![original],
                Some(_)
                    if self.keeps_library_witness(owner, viewer, rank, original, commitments) =>
                {
                    vec![original]
                }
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

        let foretold = self.hidden_face_down_counts(owner, viewer).0 as usize;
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

        let inspections = self.inspection_slots(viewer);
        let mut requirements: Vec<_> = commitments
            .slots
            .iter()
            .map(|(old, requirement)| {
                let zone = requirement.selections[0].zone;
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
        let minimums: Vec<_> = commitments
            .minimums
            .iter()
            .filter(|minimum| minimum.hidden && minimum.min > 0)
            .collect();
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
            let source = &minimum.source;
            self.state
                .zones
                .zone_objects(source.zone, source.owner)
                .iter()
                .filter(|object_id| self.object_matches_predicate(**object_id, &source.predicate))
                .count()
                < minimum.min
        }) {
            return false;
        }
        let inspections = self.inspection_slots(commitments.viewer);
        let old: Vec<_> = commitments.slots.keys().copied().collect();
        let mut candidates = Vec::with_capacity(old.len());
        for (old, requirement) in &commitments.slots {
            let source = &requirement.selections[0];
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
                    rebind(pending.applied.iter_mut().map(|id| &mut id.source), objects);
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
                        .filter(|&object| self.object_matches_predicate(object, &source.predicate))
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
            Decision::ManifestDread { looked, .. } | Decision::LookAndSelect { looked, .. } => {
                rebind(looked.iter_mut(), &rebinding.objects)
            }
            Decision::OrderLibrary { object_ids, .. } => {
                rebind(object_ids.iter_mut(), &rebinding.objects)
            }
            Decision::OrderReplacement { candidates, .. } => {
                for candidate in candidates {
                    candidate.rebind_source(&rebinding.objects);
                }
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
                zones[**slot] == minimum.source.zone
                    && game.printing_matches_predicate(**object, &minimum.source.predicate)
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
        if zones[index] != minimum.source.zone
            || game.printing_matches_predicate(object, &minimum.source.predicate)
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
                game.printing_matches_predicate(*candidate, &minimum.source.predicate)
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
