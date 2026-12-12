//! Visible cards, remembered zone facts and the remaining disclosed deck pool.
use super::{
    answer, nodes::POOL_ZONE, program, runtime_facts, AnswerLabel, CardFrame, EdgeKind, NodeData,
    ObjectNode, Projection, SceneReadError,
};
use crate::{
    agent::{action::Action, observation::visit_visible_cards},
    cards::content_pack::{accesses_outside_game, default_content_pack},
    flow::decision::{Decision, SelectionOrigin},
    state::{
        card::{CardDefId, Keywords, PrintedCharacteristics},
        game_object::{Object, ObjectId, ObjectKind, PlayerId},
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
        let mut counters = Vec::new();
        let mut emblem_choices = Vec::new();
        let mut added_colors = Vec::new();
        let global_colors = game.global_added_colors();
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
            if let Some(object_counters) = game.state.object_counters.get(&object) {
                counters.push((node, object_counters));
            }
            if let Some(choice) = record.emblem_choice() {
                emblem_choices.push((node, choice));
            }
            if let Some(colors) = super::effective_colors(game, object, global_colors) {
                added_colors.push((node, colors));
            }
            if zone == ZoneType::Graveyard {
                runtime_facts::graveyard_card_programs(
                    &game.state.turn,
                    object,
                    self.reads,
                    &mut self.nodes[node].programs,
                );
            }
            if zone == ZoneType::Hand {
                runtime_facts::drawn_card_programs(
                    &game.state.turn,
                    object,
                    self.reads,
                    &mut self.nodes[node].programs,
                );
            }
            if let Some(source) = game.preparation_source(object) {
                preparations.push((node, object, source));
            }
        });
        for (node, choice) in emblem_choices {
            self.entry_answer(node, choice)?;
        }
        for (node, colors) in added_colors {
            self.nodes[node].programs.push(super::fact(
                super::TextTerm::EffectiveColors,
                program(&colors)?,
            ));
        }
        for (node, counters) in counters {
            for counter in counters.iter() {
                self.nodes[node].programs.push(program(&counter)?);
            }
        }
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
                    let node = self.live_card(object, Some(ZoneType::Library));
                    self.remembered_library.push(node);
                    node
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
        let mut data = self.live_frame(object, record, record.keywords);
        data.is_token = matches!(record.kind(), ObjectKind::Token | ObjectKind::Copy).into();
        data.face_down =
            (zone == Some(ZoneType::Exile) && self.game.is_face_down_in_exile(object)).into();
        let node = self.zone_card(
            zone.map_or(0, |zone| zone as i32 + 1),
            record.owner,
            Some(record.definition_id),
            data,
        );
        self.cards.insert(object, node);
        node
    }

    pub(super) fn live_frame(
        &self,
        object: ObjectId,
        record: &Object,
        keywords: Keywords,
    ) -> ObjectNode {
        if !self.card_frames {
            return ObjectNode::default();
        }
        let game = self.game;
        ObjectNode::with_frame(
            game.object_pt(object),
            CardFrame {
                plus_one_counters: game
                    .state
                    .object_counters
                    .get(&object)
                    .map_or(0, |counters| counters.get(CounterKind::PlusOnePlusOne)),
                ..CardFrame::new(
                    &record.types,
                    record.is_legendary(),
                    keywords,
                    game.object_mana_value(object),
                )
            },
        )
    }

    pub(super) fn printed_frame(
        &self,
        face: &PrintedCharacteristics,
        player: PlayerId,
        mana_value: impl FnOnce() -> u8,
    ) -> ObjectNode {
        if !self.card_frames {
            return ObjectNode::default();
        }
        ObjectNode::with_frame(
            self.game.printed_pt(face, player),
            CardFrame::new(
                &face.types,
                face.is_legendary(),
                face.keywords,
                mana_value(),
            ),
        )
    }

    fn card_count(
        &mut self,
        zone: i32,
        seat: PlayerId,
        definition: Option<CardDefId>,
        count: u32,
    ) -> usize {
        let data = definition
            .filter(|_| self.card_frames)
            .and_then(|id| default_content_pack().definition(id))
            .map_or_else(ObjectNode::default, |card| {
                let face = &card.printed;
                self.printed_frame(face, seat, || {
                    face.mana_cost.as_ref().map_or(0, |cost| cost.mana_value)
                })
            });
        let node = self.zone_card(zone, seat, definition, data);
        self.nodes[node].count = count as f32;
        node
    }

    fn zone_card(
        &mut self,
        zone: i32,
        owner: PlayerId,
        definition: Option<CardDefId>,
        mut data: ObjectNode,
    ) -> usize {
        data.zone = zone;
        data.viewer_owns = (owner == self.viewer).into();
        if let Some(frame) = &mut data.frame {
            // Outside-game inventory uses zero because it has no game zone.
            frame.outside = (zone == 0).into();
        }
        self.node(NodeData::Object(data), definition, Vec::new())
    }

    pub(super) fn sideboard(&mut self, seats: [PlayerId; 2], actions: &[Action]) {
        let game = self.game;
        let in_game = self.nodes.len();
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
                Decision::SelectObjects {
                    origin: SelectionOrigin::OutsideGame,
                    selected,
                    player,
                    ..
                } if *player == self.viewer => {
                    // A search of the library and outside the game offers
                    // both: library cards keep their zone.
                    for &object in selected {
                        self.live_card(object, game.state.zones.zone_of(object));
                    }
                    for action in actions {
                        if let Action::SelectCard { object, .. } = action {
                            self.live_card(*object, game.state.zones.zone_of(*object));
                        }
                    }
                }
                _ => {}
            }
        }
        let visible_access = self.nodes[..in_game].iter().any(|node| {
            matches!(&node.data, NodeData::Object(data) if data.zone != POOL_ZONE)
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
        self.has_outside_game = self.nodes.len() > in_game;
    }
}
