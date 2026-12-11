//! Viewer-safe library facts and the shared physical-witness placement used
//! by determinization and exact-world materialization. Unspecified reorders
//! forget facts; only explicit inspection records the resulting positions.

use std::collections::BTreeMap;

use rand::{seq::SliceRandom, Rng};

use crate::{
    agent::action::AgentError,
    flow::{
        decision::Decision,
        game::Game,
        selection_sampling::HiddenCommitments,
        statics::{BoardFeature, LibraryTopAccess},
    },
    state::{
        card::CardDefId,
        game_object::{ObjectId, PlayerId},
        knowledge::LibraryKnowledge,
        zone::ZoneType,
    },
};

/// CR 401.5 covers the whole announcement, including the costs and choices
/// that run before the announcing operation commits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Announcement {
    Spell,
    Ability,
    Mana,
    Land,
    Foretell,
    Suspend,
    TurnFaceUp,
}

#[derive(Clone, Debug)]
pub(crate) struct LibraryTopAnnouncement {
    kind: Announcement,
    tops: [Option<ObjectId>; 2],
    changed: u8,
    depth: u16,
}

impl LibraryTopAnnouncement {
    pub(crate) fn changed(&self) -> Option<u8> {
        (self.changed != 0).then_some(self.changed)
    }

    pub(super) fn conceals(&self, owner: PlayerId, top: Option<ObjectId>) -> bool {
        self.changed & (1 << owner.0) != 0 || self.tops[owner.0] != top
    }

    fn renew_top(&mut self, owner: PlayerId, previous: ObjectId, renewed: ObjectId) {
        // Re-exposure alone leaves the announcement's top unchanged (CR 401.6).
        if self.tops[owner.0] == Some(previous) {
            self.tops[owner.0] = Some(renewed);
        }
    }
}

impl Game {
    /// A private choice among the top `count` cards hides what the public
    /// remembers there; the decklist keeps the printings already seen.
    pub(super) fn forget_public_library_prefix(&mut self, owner: PlayerId, count: usize) {
        self.remember_library_decklist(owner);
        self.state
            .known_library_mut(owner)
            .public
            .retain(|position, _| *position >= count);
    }

    /// Whether this library appearance is revealed, by a continuous
    /// library-top effect (CR 401.6) or by the resolving instruction
    /// (CR 701.20a). Reordering it ends that appearance (CR 701.20d).
    pub(super) fn was_revealed_in_library(&self, owner: PlayerId, object: ObjectId) -> bool {
        self.state
            .library_top_exposure
            .as_ref()
            .is_some_and(|state| state[owner.0].contains(object))
    }

    /// The resolving spell or ability keeps these cards revealed while they
    /// stay in their library (CR 701.20a). Cards elsewhere are not recorded.
    pub(crate) fn reveal_in_library(&mut self, objects: &[ObjectId]) {
        for &object in objects {
            if self.state.zones.zone_of(object) == Some(ZoneType::Library) {
                let owner = self.state[object].owner;
                self.state
                    .library_top_exposure_mut(owner)
                    .instruction
                    .insert(object);
            }
        }
    }

    /// A finished spell, ability or rule batch stops revealing the library
    /// cards it revealed; continuous library-top reveals continue.
    pub(super) fn end_instruction_reveals(&mut self) {
        let Some(exposure) = self.state.library_top_exposures_mut() else {
            return;
        };
        for seat in exposure.iter_mut() {
            seat.instruction.clear();
        }
        if exposure.iter().all(|seat| seat.is_empty()) {
            *self.state.library_top_exposures_mut() = None;
        }
    }

    pub(crate) fn has_instruction_reveals(&self) -> bool {
        self.state
            .library_top_exposure
            .as_ref()
            .is_some_and(|state| state.iter().any(|seat| !seat.instruction.is_empty()))
    }

    pub(crate) fn forget_library_order(&mut self, owner: PlayerId) {
        self.remember_library_decklist(owner);
        self.state.known_library_mut(owner).forget_order();
    }

    /// Whether both seats know this library card where it lies.
    pub(crate) fn library_position_is_public(&self, object: ObjectId) -> bool {
        let owner = self.state[object].owner;
        self.library_from_top(owner)
            .position(|other| other == object)
            .is_some_and(|position| {
                self.state.players[owner.0]
                    .known_library
                    .public
                    .contains_key(&position)
            })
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

    /// Reveal these cards; those in a library stay revealed until the
    /// resolving instruction finishes (CR 701.20a).
    pub(super) fn reveal_cards(&mut self, objects: &[ObjectId]) {
        self.remember_revealed_decklists(objects);
        for &object in objects {
            self.emit(crate::flow::event::GameEvent::CardRevealed {
                owner: self.state[object].owner,
                definition: self.state[object].definition_id,
            });
        }
        self.reveal_in_library(objects);
    }

    /// Both seats learn the positions of revealed library cards.
    pub(crate) fn reveal_library_objects(&mut self, owner: PlayerId, objects: &[ObjectId]) {
        self.state.library_order_pins_mut(owner).extend(objects);
        let facts = self.library_positions_of(owner, objects);
        let knowledge = self.state.known_library_mut(owner);
        knowledge.public.extend(facts);
        LibraryKnowledge::bound(&mut knowledge.public);
    }

    fn library_tops(&self) -> [Option<ObjectId>; 2] {
        [PlayerId(0), PlayerId(1)].map(|owner| self.state.zones.top(ZoneType::Library, owner))
    }

    /// The outer operation owns the boundary. Mana abilities can themselves
    /// ask for mana; their nested completions leave that boundary open.
    pub(super) fn begin_announcement(&mut self, kind: Announcement) {
        if let Some(announcement) = self.state.library_top_announcement_mut() {
            if announcement.kind == kind {
                announcement.depth += 1;
            }
        } else {
            let tops = self.library_tops();
            *self.state.library_top_announcement_mut() = Some(LibraryTopAnnouncement {
                kind,
                tops,
                changed: 0,
                depth: 1,
            });
        }
    }

    pub(super) fn announce(
        &mut self,
        kind: Announcement,
        accept: impl FnOnce(&mut Self) -> Result<(), AgentError>,
    ) -> Result<(), AgentError> {
        self.begin_announcement(kind);
        let result = accept(self);
        if result.is_err() {
            self.abort_announcement(kind);
        } else {
            // CR 104.4b: a successful priority action breaks a pass loop.
            self.state.priority_mut().clear_loop_watch();
        }
        result
    }

    fn close_announcement(&mut self, kind: Announcement) -> bool {
        let active = self.state.library_top_announcement_mut();
        if let Some(announcement) = active.as_mut().filter(|a| a.kind == kind) {
            announcement.depth -= 1;
            if announcement.depth == 0 {
                *active = None;
                return true;
            }
        }
        false
    }

    pub(super) fn abort_announcement(&mut self, kind: Announcement) {
        self.close_announcement(kind);
    }

    pub(super) fn complete_announcement(&mut self, kind: Announcement) {
        if self.close_announcement(kind) {
            self.refresh_visible_cards();
        }
    }

    /// Determinization replaces unknown witnesses without performing a
    /// rules move. An unchanged top stays unchanged in the sampled world.
    pub(crate) fn rebind_announced_library_tops(&mut self) {
        if self.state.library_top_announcement.is_some() {
            let tops = self.library_tops();
            self.state
                .library_top_announcement_mut()
                .as_mut()
                .unwrap()
                .tops = tops;
        }
    }

    /// Retain evidence after a complete rules instruction, before the next
    /// instruction can change the exposed cards or remove access.
    pub(crate) fn refresh_visible_cards(&mut self) {
        let has_grant = self.may_have_board_feature(BoardFeature::Visibility);
        if has_grant {
            for owner in [PlayerId(0), PlayerId(1)] {
                if !self
                    .state
                    .zones
                    .zone_objects(ZoneType::Hand, owner)
                    .is_empty()
                    && self.reveals_opponent_hand(self.next_player(owner))
                {
                    // Telepathy exposes the physical cards now. Retain deck
                    // minima without granting access to future hand slots.
                    self.remember_decklist(owner, &[]);
                }
            }
        }
        self.reconcile_library_tops(has_grant);
    }

    /// Sampling refreshes the branch's library facts without recording a
    /// sampled hand as real evidence for its other seat.
    pub(crate) fn refresh_visible_library_tops(&mut self) {
        self.reconcile_library_tops(self.may_have_board_feature(BoardFeature::Visibility));
    }

    fn reconcile_library_tops(&mut self, has_grant: bool) {
        if let Some(announcement) = &self.state.library_top_announcement {
            let tops = self.library_tops();
            let changed = (0..tops.len())
                .filter(|&seat| announcement.tops[seat] != tops[seat])
                .fold(0, |changed, seat| changed | 1 << seat);
            if changed & !announcement.changed != 0 {
                self.state
                    .library_top_announcement_mut()
                    .as_mut()
                    .unwrap()
                    .changed |= changed;
            }
        }
        let access = if has_grant {
            self.library_top_access()
        } else if self.state.library_top_exposure.is_some() {
            [LibraryTopAccess::Hidden; 2]
        } else {
            return;
        };
        for (seat, access) in access.into_iter().enumerate() {
            let owner = PlayerId(seat);
            let visible = (access != LibraryTopAccess::Hidden)
                .then(|| self.state.zones.top(ZoneType::Library, owner))
                .flatten();
            let public = access == LibraryTopAccess::Public;
            let revealed = self.update_revealed_top(owner, visible.filter(|_| public));
            if let Some(object) = revealed.or(visible) {
                self.remember_visible_top(owner, object, public);
            }
        }
        if self
            .state
            .library_top_exposure
            .as_ref()
            .is_some_and(|state| state.iter().all(|exposure| exposure.is_empty()))
        {
            *self.state.library_top_exposures_mut() = None;
        }
    }

    /// A continuous reveal emits one event each time an appearance becomes public.
    fn update_revealed_top(&mut self, owner: PlayerId, top: Option<ObjectId>) -> Option<ObjectId> {
        let previous = self
            .state
            .library_top_exposure
            .as_ref()
            .and_then(|seats| seats[owner.0].current);
        if previous == top {
            return top;
        }
        // Only a continuous reveal ends when its card returns to the top.
        let shown_before = |object| {
            self.state
                .library_top_exposure
                .as_ref()
                .is_some_and(|state| state[owner.0].revealed.contains(&object))
        };
        let current = match top {
            Some(object) if shown_before(object) => {
                let appearance = self.latest_appearance(object).expect("library top");
                let transition = self.renew_library_appearance(owner, appearance);
                let renewed = transition.arrival.into_id();
                if let Some(announcement) = self.state.library_top_announcement_mut() {
                    announcement.renew_top(
                        owner,
                        transition.departed.expect("renewed library top").id(),
                        renewed,
                    );
                }
                Some(renewed)
            }
            _ => top,
        };
        let exposure = self.state.library_top_exposure_mut(owner);
        exposure.current = current;
        if let Some(object) = current {
            exposure.revealed.insert(object);
            self.reveal_library_top(owner);
        }
        current
    }

    fn remember_visible_top(&mut self, owner: PlayerId, object: ObjectId, public: bool) {
        let definition = self.state[object].definition_id;
        let knowledge = &self.state.players[owner.0].known_library;
        if knowledge.own.get(&0) == Some(&definition)
            && (!public || knowledge.public.get(&0) == Some(&definition))
            && self.state.library_order_pins[owner.0].contains(&object)
        {
            return;
        }
        self.state.library_order_pins_mut(owner).insert(object);
        let knowledge = self.state.known_library_mut(owner);
        if public {
            knowledge.public.insert(0, definition);
            LibraryKnowledge::bound(&mut knowledge.public);
        }
        knowledge.own.insert(0, definition);
        LibraryKnowledge::bound(&mut knowledge.own);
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
                    .filter_map(Decision::library_inspection)
                    .filter(|(player, _)| *player == owner)
                {
                    facts.extend(self.library_positions_of(owner, objects));
                }
            }
        }
        let pending: Vec<_> = self
            .inspected_library_movers(viewer)
            .into_iter()
            .filter(|object| self.state.zones.contains(*object, ZoneType::Library, owner))
            .collect();
        if !pending.is_empty() {
            facts.extend(self.library_positions_of(owner, &pending));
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
                        .filter_map(Decision::library_inspection)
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
