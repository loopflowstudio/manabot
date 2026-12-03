//! Visible cards, remembered zone facts and the remaining disclosed deck pool.
use super::{
    answer, nodes::POOL_ZONE, program, AnswerLabel, EdgeKind, NodeData, ObjectNode, Projection,
    SceneReadError,
};
use crate::{
    agent::observation::visit_visible_cards,
    state::{card::CardDefId, game_object::PlayerId, zone::ZoneType},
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
            let node = self.zone_card(zone, record.owner, Some(record.definition_id));
            self.cards.insert(object, node);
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
                let node =
                    self.cards.get(&object).copied().unwrap_or_else(|| {
                        self.zone_card(ZoneType::Library, seat, Some(definition))
                    });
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
                    let node = self.zone_card(ZoneType::Hand, seat, Some(definition));
                    self.nodes[node].count = count as f32;
                    if let Some(total) = pool.get_mut(&definition) {
                        *total = total.saturating_sub(count);
                    }
                }
            }
            for (zone, count) in [(ZoneType::Hand, hand), (ZoneType::Exile, exile)] {
                if count > 0 {
                    let node = self.zone_card(zone, seat, None);
                    self.nodes[node].count = count as f32;
                }
            }
            for (definition, count) in pool.into_iter().filter(|&(_, count)| count > 0) {
                let node = self.node(
                    NodeData::Object(ObjectNode {
                        zone: POOL_ZONE,
                        viewer_owns: (seat == self.viewer).into(),
                        ..ObjectNode::default()
                    }),
                    Some(definition),
                    Vec::new(),
                );
                self.nodes[node].count = count as f32;
            }
        }
        Ok(())
    }
}
