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
            Decision, EffectFrame, FrameCompletion, ResolutionRef, SpendCompletion,
            SuspendedResolution,
        },
        game::{Game, GameState},
        proposed_event::{EventBatch, ProposedEvent},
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
    slots: BTreeMap<ObjectId, Vec<ZoneSelection>>,
    /// Active selections over a zone, in continuation order, with the count
    /// their zone must still be able to supply.
    minimums: Vec<SelectionMinimum>,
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
            let mapping = game.replace_manifest_backings(&self.manifests, &deal.manifests);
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
    source: ZoneSelection,
    min: usize,
    selected: usize,
    hidden: bool,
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
    objects.extend(game.hidden_face_down_exile(owner, viewer));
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

    pub(crate) fn hidden_slots(&self, owner: PlayerId, viewer: PlayerId) -> HiddenSlots {
        let (foretold, face_down_exile) = self
            .hidden_face_down_exile(owner, viewer)
            .into_iter()
            .partition(|object| self.is_foretold(*object));
        HiddenSlots {
            foretold,
            face_down_exile,
            manifests: self.hidden_manifests(owner, viewer).collect(),
        }
    }

    /// Back the manifests in battlefield order and return where displaced
    /// printings went so pending zone assignments can follow them.
    fn replace_manifest_backings(
        &mut self,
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
                (*to, id, row.clone())
            })
            .collect();
        for (to, id, row) in assignments {
            let card = self.state.card_of(to).expect("sampled physical card");
            self.state.cards.assign_printing(card, id);
            self.state.objects[to.slot()].assign_hidden_printing(id, row);
        }
        mapping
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
        for (evaluated, object_id, discard) in self.pending_hand_discards() {
            if evaluated
                && self
                    .hand_replacements(object_id, discard)
                    .iter()
                    .any(|candidate| candidate.names_card(object_id))
            {
                pinned.push(object_id);
            }
        }
        pinned.extend(
            self.captured_bindings()
                .filter(|binding| {
                    binding.known_to[viewer.0]
                        && self.state.live(binding.object) == Some(binding.object)
                })
                .map(|binding| binding.object),
        );
        if let Some(suspended) = &self.state.suspended_decision {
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

    /// Hand discards still pending in any suspended batch, with whether their
    /// replacement options have already been evaluated (at or before cursor).
    fn pending_hand_discards(
        &self,
    ) -> impl Iterator<
        Item = (
            bool,
            ObjectId,
            Option<crate::flow::proposed_event::DiscardCause>,
        ),
    > + '_ {
        self.pending_batches().flat_map(|batch| {
            batch
                .events
                .iter()
                .enumerate()
                .filter_map(move |(index, pending)| match &pending.event {
                    ProposedEvent::ZoneMove {
                        from: Some(ZoneType::Hand),
                        object_id,
                        entry,
                        ..
                    } if entry.discard.is_some() => {
                        Some((index <= batch.cursor, *object_id, entry.discard))
                    }
                    _ => None,
                })
        })
    }

    fn discard_replacement_predicate(
        &self,
        object: ObjectId,
        discard: Option<crate::flow::proposed_event::DiscardCause>,
        owner: PlayerId,
        viewer: PlayerId,
        pinned: &[ObjectId],
    ) -> CardPredicate {
        let original = self.hand_replacements(object, discard);
        let mut tested = std::collections::BTreeSet::new();
        let mut names = std::collections::BTreeSet::new();
        for candidate in unseen_objects(self, owner, viewer, pinned) {
            let (definition, printing) = self.state[candidate].retained_base();
            if tested.insert(definition) && self.hand_replacements(candidate, discard) == original {
                names.insert(printing.name.clone());
            }
        }
        CardPredicate {
            any_of: names
                .into_iter()
                .map(|name| CardPredicate {
                    named: Some(name),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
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
        let mut slots = BTreeMap::<ObjectId, Vec<ZoneSelection>>::new();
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
                    let constraints = slots.entry(*object).or_default();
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
                                selected: selected.len(),
                                hidden: hidden_from(self, source, viewer),
                            });
                        }
                    }
                    ResolutionRef::Decision(_) => {}
                }
            }
            // Every not-yet-committed discard needs a distinct hand slot.
            // At and before the cursor its replacement options have already
            // been evaluated. A substitute must reproduce those options; later
            // members will be evaluated using their newly assigned printing.
            for (evaluated, object_id, discard) in self.pending_hand_discards() {
                let owner = self.state[object_id].owner;
                if self.shares_information(viewer, owner)
                    || pinned.binary_search(&object_id).is_ok()
                {
                    continue;
                }
                let predicate = if evaluated {
                    self.discard_replacement_predicate(object_id, discard, owner, viewer, &pinned)
                } else {
                    CardPredicate::default()
                };
                retain(
                    &Some(ZoneSelection {
                        owner,
                        zone: ZoneType::Hand,
                        predicate,
                    }),
                    std::slice::from_ref(&object_id),
                );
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
                if let Decision::LookAndSelect {
                    predicate,
                    min_select,
                    selected,
                    ..
                } = decision
                {
                    let matches =
                        |object: &&ObjectId| self.object_matches_predicate(**object, predicate);
                    let known_matching = objects
                        .iter()
                        .filter(matches)
                        .filter(|object| pinned.binary_search(object).is_ok())
                        .count();
                    let needed = min_select
                        .saturating_sub(*selected)
                        .saturating_sub(known_matching);
                    let required: Vec<_> = objects
                        .iter()
                        .filter(matches)
                        .filter(|object| pinned.binary_search(object).is_err())
                        .take(needed)
                        .copied()
                        .collect();
                    retain(
                        &Some(ZoneSelection {
                            owner,
                            zone: ZoneType::Library,
                            predicate: predicate.clone(),
                        }),
                        &required,
                    );
                }
            }
        }
        for binding in self.captured_bindings() {
            retain(&binding.selection, std::slice::from_ref(&binding.object));
        }
        HiddenCommitments {
            viewer,
            pinned,
            slots,
            minimums,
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
            let mut candidates: Vec<Vec<usize>> = commitments
                .slots
                .iter()
                .map(|(old, constraints)| {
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
                            }) && constraints
                                .iter()
                                .all(|source| matches_slot(self, source, owner, *zone, *object))
                        })
                        .map(|(index, _)| index)
                        .collect()
                })
                .collect();
            for minimum in &commitments.minimums {
                let source = &minimum.source;
                if source.owner != owner
                    || !matches!(source.zone, ZoneType::Hand | ZoneType::Library)
                {
                    continue;
                }
                let eligible: Vec<_> = slots
                    .iter()
                    .enumerate()
                    .filter(|(_, (zone, object, _))| {
                        source.zone == *zone
                            && self.printing_matches_predicate(*object, &source.predicate)
                    })
                    .map(|(index, _)| index)
                    .collect();
                for _ in minimum.selected..minimum.min {
                    candidates.push(eligible.clone());
                }
            }
            allocation.ways *= orders;
            complete_assignment(&candidates).is_some()
        });
        allocations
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
        for (old, constraints) in &commitments.slots {
            let source = &constraints[0];
            let mut eligible: Vec<_> = self
                .state
                .zones
                .zone_objects(source.zone, source.owner)
                .iter()
                .copied()
                .filter(|object_id| {
                    constraints.iter().all(|constraint| {
                        matches_slot(self, constraint, source.owner, source.zone, *object_id)
                    })
                })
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
            commitments.viewer,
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
        rebinding: &Rebinding,
    ) {
        self.rebind_frame_selection(&mut suspended.frame, rebinding);
        self.rebind_decision_selection(&mut suspended.decision, rebinding);
    }

    fn rebind_frame_selection(&self, frame: &mut EffectFrame, rebinding: &Rebinding) {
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

    fn rebind_completion_selection(&self, completion: &mut FrameCompletion, rebinding: &Rebinding) {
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

    fn rebind_decision_selection(&self, decision: &mut Decision, rebinding: &Rebinding) {
        match decision {
            Decision::SelectCards {
                from,
                pool,
                candidates,
                selected,
                ..
            } => {
                rebind(selected.iter_mut(), &rebinding.objects);
                rebind(pool.iter_mut(), &rebinding.objects);
                if let Some(source) = from
                    .as_ref()
                    .filter(|source| hidden_from(self, source, rebinding.viewer))
                {
                    *candidates = self
                        .selection_zone_cards(source.owner, source.zone)
                        .into_iter()
                        .filter(|card| {
                            self.object_matches_predicate(
                                self.state.object_of(*card),
                                &source.predicate,
                            )
                        })
                        .filter_map(|card| self.state.live(self.state.object_of(card)))
                        .collect();
                } else {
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
struct Rebinding {
    viewer: PlayerId,
    objects: BTreeMap<ObjectId, ObjectId>,
}

impl Rebinding {
    fn new(viewer: PlayerId, mapping: impl Iterator<Item = (ObjectId, ObjectId)>) -> Self {
        Self {
            viewer,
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
