//! Viewer-safe library facts and the shared physical-witness placement used
//! by determinization and exact-world materialization. Unspecified reorders
//! forget facts; only explicit inspection records the resulting positions.

use std::collections::BTreeMap;

use rand::{seq::SliceRandom, Rng};

use crate::{
    flow::{
        decision::{Decision, FrameCompletion, ResolutionRef},
        game::Game,
        selection_sampling::HiddenCommitments,
        statics::LibraryTopAccess,
    },
    state::{
        card::CardDefId,
        game_object::{ObjectId, PlayerId},
        knowledge::LibraryKnowledge,
        zone::ZoneType,
    },
};

impl Game {
    pub(crate) fn forget_library_order(&mut self, owner: PlayerId) {
        self.remember_library_decklist(owner);
        self.state.known_library_mut(owner).forget_order();
    }

    /// `owner`'s library from the top: position 0 is the next card drawn.
    pub(crate) fn library_from_top(&self, owner: PlayerId) -> impl Iterator<Item = ObjectId> + '_ {
        self.state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .iter()
            .rev()
            .copied()
    }

    fn library_definition_at(&self, owner: PlayerId, position: usize) -> Option<CardDefId> {
        self.library_from_top(owner)
            .nth(position)
            .map(|object| self.state[object].definition_id)
    }

    /// Current positions and definitions of those `objects` in `owner`'s library.
    fn library_positions_of(
        &self,
        owner: PlayerId,
        objects: &[ObjectId],
    ) -> Vec<(usize, CardDefId)> {
        self.library_from_top(owner)
            .enumerate()
            .filter(|(_, object)| objects.contains(object))
            .map(|(position, object)| (position, self.state[object].definition_id))
            .collect()
    }

    pub(crate) fn library_facts(
        &self,
        owner: PlayerId,
        viewer: PlayerId,
    ) -> BTreeMap<usize, CardDefId> {
        let knowledge = &self.state.players[owner.0].known_library;
        let mut facts = knowledge.public.clone();
        let visible_top = self
            .sees_library_top(viewer, owner)
            .then(|| self.library_definition_at(owner, 0))
            .flatten();
        if self.shares_information(viewer, owner) {
            let mut private = knowledge.own.clone();
            if let Some(definition) = visible_top {
                private.insert(0, definition);
            }
            LibraryKnowledge::bound(&mut private);
            facts.extend(private);
        } else if let Some(definition) = visible_top {
            facts.insert(0, definition);
        }
        facts
    }

    /// Called only for cards the owner has inspected, in their resulting
    /// order. True positions are private; this never changes the public view.
    pub(crate) fn remember_library_objects(&mut self, owner: PlayerId, objects: &[ObjectId]) {
        self.state.library_order_pins_mut(owner).extend(objects);
        let facts = self.library_positions_of(owner, objects);
        let knowledge = self.state.known_library_mut(owner);
        knowledge.own.extend(facts);
        LibraryKnowledge::bound(&mut knowledge.own);
    }

    /// Cards put into one library position together: their owner arranges
    /// them and need not reveal the order (CR 401.4), so neither position
    /// stays public while the owner remembers both.
    pub(crate) fn arrange_library_objects(&mut self, owner: PlayerId, objects: &[ObjectId]) {
        self.remember_library_decklist(owner);
        let positions = self.library_positions_of(owner, objects);
        let knowledge = self.state.known_library_mut(owner);
        for (position, _) in positions {
            knowledge.public.remove(&position);
        }
        self.remember_library_objects(owner, objects);
    }

    /// Both seats learn the top position even if the revealed card stays there.
    pub(crate) fn reveal_library_top(&mut self, owner: PlayerId) -> Option<ObjectId> {
        let object = self.state.zones.top(ZoneType::Library, owner)?;
        let definition = self.state[object].definition_id;
        self.remember_decklist(owner, &[object]);
        let knowledge = self.state.known_library_mut(owner);
        knowledge.public.insert(0, definition);
        LibraryKnowledge::bound(&mut knowledge.public);
        self.emit(crate::flow::event::GameEvent::CardRevealed { owner, definition });
        Some(object)
    }

    pub(super) fn reveal_cards(&mut self, objects: &[ObjectId]) {
        self.remember_revealed_decklists(objects);
        for &object in objects {
            self.emit(crate::flow::event::GameEvent::CardRevealed {
                owner: self.state[object].owner,
                definition: self.state[object].definition_id,
            });
        }
    }

    /// Both seats learn the positions of revealed library cards.
    pub(crate) fn reveal_library_objects(&mut self, owner: PlayerId, objects: &[ObjectId]) {
        self.state.library_order_pins_mut(owner).extend(objects);
        let facts = self.library_positions_of(owner, objects);
        let knowledge = self.state.known_library_mut(owner);
        knowledge.public.extend(facts);
        LibraryKnowledge::bound(&mut knowledge.public);
    }

    pub(super) fn begin_library_top_announcement(&mut self) -> bool {
        if self.state.library_top_announcement.is_some() || !self.may_look_at_library_top() {
            return false;
        }
        let tops =
            [PlayerId(0), PlayerId(1)].map(|owner| self.state.zones.top(ZoneType::Library, owner));
        *self.state.library_top_announcement_mut() = Some(Box::new(tops));
        true
    }

    pub(super) fn finish_library_top_announcement(&mut self) {
        if self.state.library_top_announcement.is_some()
            && self.pending_choice.is_none()
            && self.state.cast_caller.is_none()
            && !self
                .state
                .suspended_decision
                .as_ref()
                .is_some_and(|pending| {
                    pending.continuation().into_iter().any(|part| match part {
                        ResolutionRef::Frame(frame) => matches!(
                            frame.completion,
                            FrameCompletion::Paid { .. }
                                | FrameCompletion::Activated { .. }
                                | FrameCompletion::TurnFaceUp(_)
                                | FrameCompletion::ManaOutput(_)
                                | FrameCompletion::DiscardPayment(_)
                                | FrameCompletion::PlayLand
                        ),
                        ResolutionRef::Decision(decision) => matches!(
                            decision,
                            Decision::ManaUpfront { .. } | Decision::ManaChoice { .. }
                        ),
                    })
                })
        {
            self.end_library_top_announcement();
        }
    }

    pub(super) fn end_library_top_announcement(&mut self) {
        *self.state.library_top_announcement_mut() = None;
    }

    /// Reconcile access after a complete rules instruction, before the next
    /// instruction or its offers can bind the top's exact appearance.
    pub(crate) fn refresh_visible_library_tops(&mut self) {
        if let Some(tops) = self.state.library_top_announcement.as_deref() {
            let remaining = [PlayerId(0), PlayerId(1)].map(|owner| {
                tops[owner.0]
                    .filter(|&top| self.state.zones.top(ZoneType::Library, owner) == Some(top))
            });
            if remaining != *tops {
                **self
                    .state
                    .library_top_announcement_mut()
                    .as_mut()
                    .expect("announced action") = remaining;
            }
        }
        let access = if self.may_look_at_library_top() {
            self.library_top_access()
        } else if self.state.library_top_exposure.is_some() {
            [LibraryTopAccess::Hidden; 2]
        } else {
            return;
        };
        for owner in [PlayerId(0), PlayerId(1)] {
            let access = access[owner.0];
            let mut visible = (access != LibraryTopAccess::Hidden)
                .then(|| self.state.zones.top(ZoneType::Library, owner))
                .flatten();
            let previous = self
                .state
                .library_top_exposure
                .as_ref()
                .and_then(|state| state[owner.0].current);
            let public = visible.filter(|_| access == LibraryTopAccess::Public);
            if previous != public {
                if let Some(mut object) = public {
                    if self
                        .state
                        .library_top_exposure_mut()
                        .get_or_insert_with(Default::default)[owner.0]
                        .revealed
                        .remove(&object)
                    {
                        object = self.state.renew_library_top(owner, object);
                    }
                    let exposure = &mut self
                        .state
                        .library_top_exposure_mut()
                        .as_mut()
                        .expect("public exposure")[owner.0];
                    exposure.current = Some(object);
                    exposure.revealed.insert(object);
                    self.reveal_library_top(owner);
                    visible = Some(object);
                } else {
                    self.state
                        .library_top_exposure_mut()
                        .as_mut()
                        .expect("previous exposure")[owner.0]
                        .current = None;
                }
            }
            if let Some(object) = visible {
                let definition = self.state[object].definition_id;
                let knowledge = &self.state.players[owner.0].known_library;
                if (access != LibraryTopAccess::Public
                    || knowledge.public.get(&0) == Some(&definition))
                    && knowledge.own.get(&0) == Some(&definition)
                    && self.state.library_order_pins[owner.0].contains(&object)
                {
                    continue;
                }
                self.state.library_order_pins_mut(owner).insert(object);
                let knowledge = self.state.known_library_mut(owner);
                if access == LibraryTopAccess::Public {
                    knowledge.public.insert(0, definition);
                    LibraryKnowledge::bound(&mut knowledge.public);
                }
                knowledge.own.insert(0, definition);
                LibraryKnowledge::bound(&mut knowledge.own);
            }
        }
        if self
            .state
            .library_top_exposure
            .as_ref()
            .is_some_and(|state| state.iter().all(|exposure| exposure.revealed.is_empty()))
        {
            *self.state.library_top_exposure_mut() = None;
        }
    }

    /// Reserve distinct physical witnesses before dealing a hand or foretold
    /// slots. Lowest-slot witnesses preserve the existing canonical convention.
    pub(crate) fn reserve_library_facts(
        &self,
        owner: PlayerId,
        viewer: PlayerId,
        pool: &mut Vec<ObjectId>,
        commitments: &HiddenCommitments,
    ) -> Option<Vec<(usize, ObjectId)>> {
        if self.inspects_zone(viewer, owner, ZoneType::Library) {
            let reserved: Vec<_> = self.library_from_top(owner).enumerate().collect();
            pool.retain(|object| !self.state.zones.contains(*object, ZoneType::Library, owner));
            return Some(reserved);
        }
        let mut reserved = Vec::new();
        for (position, definition) in self.library_deal_facts(owner, viewer) {
            let original = self.library_from_top(owner).nth(position)?;
            if commitments.pins(original) {
                if let Some(index) = pool.iter().position(|object| *object == original) {
                    pool.remove(index);
                }
                reserved.push((position, original));
                continue;
            }
            let index = pool
                .iter()
                .enumerate()
                .filter(|(_, object)| {
                    self.state[**object].retained_base().0 == definition
                        && !commitments.pins(**object)
                })
                .min_by_key(|(_, object)| object.slot())
                .map(|(index, _)| index)?;
            reserved.push((position, pool.remove(index)));
        }
        Some(reserved)
    }

    pub(super) fn library_deal_facts(
        &self,
        owner: PlayerId,
        viewer: PlayerId,
    ) -> BTreeMap<usize, CardDefId> {
        let mut facts = self.library_facts(owner, viewer);
        if self.shares_information(viewer, owner) {
            if let Some(suspended) = &self.state.suspended_decision {
                for (_, objects) in suspended
                    .decisions()
                    .filter_map(Decision::inspected_library_objects)
                    .filter(|(player, _)| *player == owner)
                {
                    facts.extend(self.library_positions_of(owner, objects));
                }
            }
        }
        if let Some(suspended) = &self.state.suspended_decision {
            for decision in suspended.decisions() {
                if let Decision::ChoosePile {
                    owner: pile_owner,
                    face_up,
                    ..
                } = decision
                {
                    if *pile_owner == owner {
                        facts.extend(self.library_positions_of(owner, face_up));
                    }
                }
            }
        }
        facts
    }

    /// Mix held-out library cards back into the random remainder, then place
    /// exact positions. The returned library runs bottom to top.
    pub(crate) fn place_library_facts(
        mut remainder: Vec<ObjectId>,
        mut pinned: Vec<ObjectId>,
        reserved: Vec<(usize, ObjectId)>,
        rng: &mut impl Rng,
    ) -> Option<Vec<ObjectId>> {
        pinned.retain(|object| !reserved.iter().any(|(_, fixed)| fixed == object));
        if !pinned.is_empty() {
            remainder.extend(pinned);
            remainder.shuffle(rng);
        }
        if reserved.is_empty() {
            return Some(remainder);
        }
        let size = remainder.len() + reserved.len();
        let mut positions = vec![None; size];
        for (from_top, object) in reserved {
            let index = size.checked_sub(from_top + 1)?;
            if positions[index].replace(object).is_some() {
                return None;
            }
        }
        let mut remainder = remainder.into_iter();
        for position in &mut positions {
            if position.is_none() {
                *position = remainder.next();
            }
        }
        positions.into_iter().collect()
    }

    /// Sampling changes the unshared opponent's private deal, so only facts
    /// the sampling viewer received survive in that opponent's private view.
    pub(crate) fn refresh_sampled_library_knowledge(&mut self, viewer: PlayerId) {
        let opponent = PlayerId(1 - viewer.0);
        if !self.shares_information(viewer, opponent) {
            let public = self.state.players[opponent.0].known_library.public.clone();
            // Rebind surviving facts to the sampled physical witnesses. The
            // displaced opponent's private placements belong to the old deal.
            if self.hypothesized_for.matches(viewer)
                || !self.state.library_order_pins[opponent.0].is_empty()
                || !public.is_empty()
            {
                let mut pins = self.pinned_objects(viewer);
                pins.retain(|object| {
                    self.state
                        .zones
                        .contains(*object, ZoneType::Library, opponent)
                });
                if let Some(suspended) = &self.state.suspended_decision {
                    for (_, objects) in suspended
                        .decisions()
                        .filter_map(Decision::inspected_library_objects)
                        .filter(|(owner, _)| *owner == opponent)
                    {
                        pins.extend_from_slice(objects);
                    }
                }
                pins.extend(
                    self.library_from_top(opponent)
                        .enumerate()
                        .filter_map(|(rank, object)| public.contains_key(&rank).then_some(object)),
                );
                *self.state.library_order_pins_mut(opponent) = pins.into_iter().collect();
            }
            self.state.known_library_mut(opponent).own = public;
        }
    }

    pub(crate) fn library_knowledge_holds(&self, viewer: PlayerId) -> bool {
        [PlayerId(0), PlayerId(1)].into_iter().all(|owner| {
            self.library_facts(owner, viewer)
                .into_iter()
                .all(|(position, definition)| {
                    self.library_definition_at(owner, position) == Some(definition)
                })
        })
    }

    pub(crate) fn hand_knowledge_holds(&self, owner: PlayerId) -> bool {
        let hand = self.state.zones.zone_objects(ZoneType::Hand, owner);
        self.state.players[owner.0]
            .known_hand
            .iter()
            .all(|(definition, minimum)| {
                hand.iter()
                    .filter(|object| self.state[**object].definition_id == *definition)
                    .count()
                    >= *minimum as usize
            })
    }

    pub(crate) fn assert_library_knowledge(&self) {
        #[cfg(debug_assertions)]
        for owner in [PlayerId(0), PlayerId(1)] {
            assert!(
                self.hand_knowledge_holds(owner),
                "false known hand minimum for {owner:?}"
            );
            let player = &self.state.players[owner.0];
            let knowledge = &player.known_library;
            for facts in [&knowledge.public, &knowledge.own] {
                for (position, definition) in facts {
                    assert_eq!(
                        self.library_definition_at(owner, *position),
                        Some(*definition),
                        "false library fact for {owner:?} at {position}"
                    );
                }
            }
        }
    }
}
