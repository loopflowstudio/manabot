//! Visible cards, remembered zone facts and the remaining disclosed deck pool.
use super::{
    answer, nodes::POOL_ZONE, program, AnswerLabel, EdgeKind, NodeData, ObjectNode, Projection,
    SceneReadError,
};
use crate::{
    agent::{action::Action, observation::visit_visible_cards},
    cards::content_pack::{accesses_outside_game, default_content_pack},
    flow::decision::{Decision, SelectionOrigin},
    state::{
        card::{CardDefId, PrintedCharacteristics},
        game_object::{ObjectId, PlayerId},
        permanent::CounterKind,
        zone::ZoneType,
    },
};
use std::collections::{BTreeMap, HashSet};

impl Projection<'_> {
    pub(super) fn zone_cards(&mut self, seats: [PlayerId; 2]) -> Result<(), SceneReadError> {
        let game = self.game;
        let visible = game.visible_objects(self.viewer);
        let mut concealed = seats.map(|seat| {
            [ZoneType::Hand, ZoneType::Exile].map(|zone| game.state.zones.size(zone, seat))
        });
        let mut shown_hand = BTreeMap::<CardDefId, u32>::new();
        let mut preparations = Vec::new();
        visit_visible_cards(game, &visible, |object, zone| {
            if matches!(zone, ZoneType::Battlefield | ZoneType::Stack) {
                return;
            }
            let record = &game.state[object];
            let other = usize::from(record.owner != self.viewer);
            match zone {
                ZoneType::Hand => {
                    concealed[other][0] -= 1;
                    if other == 1 {
                        *shown_hand.entry(record.definition_id).or_default() += 1;
                    }
                }
                ZoneType::Exile => concealed[other][1] -= 1,
                _ => {}
            }
            let node = self.live_card(object, Some(zone));
            if let Some(source) = game.preparation_source(object) {
                preparations.push((node, object, source));
            }
        });
        for link in &game.state.exile_links {
            if game.state.zones.zone_of(link.exiled_object) == Some(ZoneType::Exile) {
                if let Some(&holder) = self.cards.get(&link.source) {
                    self.object_edge(
                        holder,
                        link.exiled_object,
                        answer(AnswerLabel::ExiledObject),
                    );
                }
            }
        }
        for (node, object, source) in preparations {
            self.nodes[node]
                .programs
                .push(program(&game.state[object].spell_effects)?);
            self.object_edge(node, source, (EdgeKind::Source, None));
        }

        for (seat, [mut hand, exile]) in seats.into_iter().zip(concealed) {
            let mut ranked = HashSet::new();
            let mut library = game.library_from_top(seat).enumerate();
            for (position, definition) in game.library_facts(seat, self.viewer) {
                let (_, object) = library
                    .find(|&(i, _)| i == position)
                    .expect("known library position");
                ranked.insert(object);
                let node = if let Some(&node) = self.cards.get(&object) {
                    node
                } else if game.state[object].definition_id == definition {
                    self.remembered_library.push(object);
                    self.live_card(object, Some(ZoneType::Library))
                } else {
                    self.card_count(ZoneType::Library as i32 + 1, seat, Some(definition), 1)
                };
                if let NodeData::Object(data) = &mut self.nodes[node].data {
                    data.rank = position as i32 + 1;
                }
            }
            let mut pool = BTreeMap::<CardDefId, u32>::new();
            if game.decklist_known(seat, self.viewer) {
                for object in visible.unseen_objects(seat) {
                    // Unseen battlefield entries are face-down permanents.
                    // Their public row exposes the occurrence, while their
                    // printing stays in the pool with the other hidden cards.
                    let shown = self.cards.contains_key(&object)
                        && game.state.zones.zone_of(object) != Some(ZoneType::Battlefield);
                    if !shown && !ranked.contains(&object) {
                        let (printing, _) = game.state[object].retained_base();
                        *pool.entry(printing).or_default() += 1;
                    }
                }
            }
            if seat != self.viewer {
                for (&definition, &known) in &game.state.players[seat.0].known_hand {
                    let count =
                        known.saturating_sub(shown_hand.get(&definition).copied().unwrap_or(0));
                    if count == 0 {
                        continue;
                    }
                    hand -= count as usize;
                    self.card_count(ZoneType::Hand as i32 + 1, seat, Some(definition), count);
                    if let Some(total) = pool.get_mut(&definition) {
                        *total = total.saturating_sub(count);
                    }
                }
            }
            for (zone, count) in [(ZoneType::Hand, hand), (ZoneType::Exile, exile)] {
                if count > 0 {
                    self.card_count(zone as i32 + 1, seat, None, count as u32);
                }
            }
            for (definition, count) in pool.into_iter().filter(|&(_, count)| count > 0) {
                self.card_count(POOL_ZONE, seat, Some(definition), count);
            }
        }
        Ok(())
    }

    /// The caller has disclosed this exact appearance through a zone,
    /// inspection, reveal, or the viewer's published outside-game decision.
    pub(super) fn live_card(&mut self, object: ObjectId, zone: Option<ZoneType>) -> usize {
        if let Some(&node) = self.cards.get(&object) {
            return node;
        }
        let record = self.game.state.entry_object(object);
        let node = self.node(
            NodeData::Object(ObjectNode {
                zone: zone.map_or(0, |zone| zone as i32 + 1),
                outside: zone.is_none().into(),
                viewer_owns: (record.owner == self.viewer).into(),
                ..self.live_frame(object)
            }),
            Some(record.definition_id),
            Vec::new(),
        );
        self.cards.insert(object, node);
        node
    }

    pub(super) fn live_frame(&self, object: ObjectId) -> ObjectNode {
        let game = self.game;
        let record = game.state.entry_object(object);
        ObjectNode {
            plus_one_counters: self.card_counters(object),
            ..ObjectNode::frame(
                &record.types,
                record.is_legendary(),
                record.keywords,
                game.object_pt(object),
                game.object_mana_value(object),
            )
        }
    }

    pub(super) fn card_counters(&self, object: ObjectId) -> i32 {
        self.game
            .state
            .object_counters
            .get(&object)
            .map_or(0, |counters| counters.get(CounterKind::PlusOnePlusOne))
    }

    pub(super) fn printed_frame(
        &self,
        face: &PrintedCharacteristics,
        player: PlayerId,
        mana_value: u8,
    ) -> ObjectNode {
        ObjectNode::frame(
            &face.types,
            face.is_legendary(),
            face.keywords,
            self.game.printed_pt(face, player),
            mana_value,
        )
    }

    fn card_count(
        &mut self,
        zone: i32,
        seat: PlayerId,
        definition: Option<CardDefId>,
        count: u32,
    ) -> usize {
        let frame = definition
            .and_then(|id| default_content_pack().definition(id))
            .map_or_else(ObjectNode::default, |card| {
                let face = &card.printed;
                let mana_value = face.mana_cost.as_ref().map_or(0, |cost| cost.mana_value);
                self.printed_frame(face, seat, mana_value)
            });
        let node = self.node(
            NodeData::Object(ObjectNode {
                zone,
                outside: (zone == 0).into(),
                viewer_owns: (seat == self.viewer).into(),
                ..frame
            }),
            definition,
            Vec::new(),
        );
        self.nodes[node].count = count as f32;
        node
    }

    pub(super) fn sideboard(&mut self, seats: [PlayerId; 2], actions: &[Action]) {
        let game = self.game;
        for object in game.revealed_outside_game() {
            self.live_card(object, None);
        }
        if let Some(suspended) = &game.state.suspended_decision {
            match &suspended.decision {
                Decision::Learn { .. } => {
                    for action in actions {
                        if let Action::LearnTakeLesson { object, .. } = action {
                            self.live_card(*object, None);
                        }
                    }
                }
                Decision::SelectCards {
                    origin: SelectionOrigin::OutsideGame,
                    selected,
                    player,
                    ..
                } if *player == self.viewer => {
                    for &object in selected {
                        self.live_card(object, None);
                    }
                    for action in actions {
                        if let Action::SelectCard { object, .. } = action {
                            self.live_card(*object, None);
                        }
                    }
                }
                _ => {}
            }
        }
        let visible_access = self.nodes.iter().any(|node| {
            matches!(&node.data, NodeData::Object(data) if data.zone != POOL_ZONE && data.outside == 0)
                && node
                    .definition
                    .is_some_and(|id| accesses_outside_game(CardDefId(id)))
        });
        for seat in seats {
            let player = &game.state.players[seat.0];
            if player.sideboard.is_empty() || !game.decklist_known(seat, self.viewer) {
                continue;
            }
            let disclosed_access = || {
                player
                    .deck
                    .iter()
                    .any(|&card| accesses_outside_game(game.state.cards[card].definition))
            };
            if !visible_access && !disclosed_access() {
                continue;
            }
            let mut counts = BTreeMap::<CardDefId, u32>::new();
            for card in game.remaining_sideboard(seat) {
                if !self.cards.contains_key(&game.state.object_of(card)) {
                    *counts.entry(game.state.cards[card].definition).or_default() += 1;
                }
            }
            for (definition, count) in counts {
                self.card_count(0, seat, Some(definition), count);
            }
        }
    }
}
