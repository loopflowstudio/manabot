//! Counterfactual edits at a live decision. A batch resolves observed ids
//! against the original position and applies each edit to a rollback snapshot.
//! Quiet moves record card facts without running replacements or rules events.

use std::collections::BTreeSet;

use rand::Rng;

use crate::{
    agent::{
        action::{ActionSpaceKind, AgentError},
        policy_history,
    },
    cards::content_pack::{default_content_pack, ContentPack, DefinitionKind},
    flow::{
        combat::DeclarationKind,
        game::Game,
        identity::LatestAppearance,
        proposed_event::{LibraryDeparture, ZoneEntry},
        trigger::DelayedTriggerEvent,
    },
    state::{
        binding::ObjectBinding,
        card::CardDefId,
        game_object::{AttachmentTarget, ObjectId, PermanentId, PlayerId},
        knowledge::LibraryKnowledge,
        permanent::CounterKind,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermanentDestination {
    Graveyard,
    Exile,
    LibraryBottom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardDestination {
    Hand,
    Graveyard,
    Exile,
    LibraryBottom,
}

impl CardDestination {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hand => "hand",
            Self::Graveyard => "graveyard",
            Self::Exile => "exile",
            Self::LibraryBottom => "library_bottom",
        }
    }

    fn zone_type(self) -> ZoneType {
        match self {
            Self::Hand => ZoneType::Hand,
            Self::Graveyard => ZoneType::Graveyard,
            Self::Exile => ZoneType::Exile,
            Self::LibraryBottom => ZoneType::Library,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceZone {
    Library,
    Hand,
    Graveyard,
    Exile,
}

impl SourceZone {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Library => "library",
            Self::Hand => "hand",
            Self::Graveyard => "graveyard",
            Self::Exile => "exile",
        }
    }
}

/// A pre-batch appearance selected for a quiet move. An automatic hand
/// selection can leave enough other copies to satisfy the public minimum.
struct SourceCard {
    object: ObjectId,
    from: ZoneType,
    preserve_hand_minimum: bool,
}

/// An edit to a live game, addressed by observation ids, native seats or catalog names.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GameStateEdit {
    MovePermanent {
        permanent: i32,
        to: PermanentDestination,
    },
    SetTapped {
        permanent: i32,
        tapped: bool,
    },
    SetDamage {
        permanent: i32,
        damage: i32,
    },
    SetCounters {
        permanent: i32,
        // The journal tag already uses "kind".
        counter: CounterKind,
        count: i32,
    },
    SetLife {
        player: usize,
        life: i32,
    },
    CreateToken {
        key: String,
        controller: usize,
        ready: bool,
        tapped: bool,
    },
    MoveToBattlefield {
        player: usize,
        name: String,
        zone: Option<SourceZone>,
        controller: Option<usize>,
        ready: bool,
        tapped: bool,
        attached_to: Option<i32>,
    },
    ClearHand {
        player: usize,
    },
    MoveCard {
        player: usize,
        name: String,
        zone: Option<SourceZone>,
        to: CardDestination,
    },
}

fn edit_player(player: usize, seats: usize) -> Result<PlayerId, AgentError> {
    if player >= seats {
        return Err(AgentError(format!(
            "game state edits: invalid player {player}"
        )));
    }
    Ok(PlayerId(player))
}

pub fn validate_edit_token(key: &str) -> Result<(), AgentError> {
    if default_content_pack().token_id(key).is_none() {
        return Err(AgentError(format!(
            "game state edits: unknown token key {key:?}"
        )));
    }
    Ok(())
}

pub fn validate_edit_card_name(pack: &ContentPack, name: &str) -> Result<CardDefId, AgentError> {
    let definition = pack
        .definition_id(name)
        .ok_or_else(|| AgentError(format!("game state edits: unknown card {name:?}")))?;
    let row = pack.row(definition).expect("registered card");
    if row.kind != DefinitionKind::Card {
        return Err(AgentError(format!(
            "game state edits: {name:?} is not a front-face card"
        )));
    }
    Ok(definition)
}

pub fn validate_move_card_zones(
    to: CardDestination,
    zone: Option<SourceZone>,
) -> Result<(), AgentError> {
    let same = matches!(
        (to, zone),
        (CardDestination::Hand, Some(SourceZone::Hand))
            | (CardDestination::Graveyard, Some(SourceZone::Graveyard))
            | (CardDestination::Exile, Some(SourceZone::Exile))
    );
    if same {
        return Err(AgentError(format!(
            "game state edits: cannot move a card from {} to {}",
            to.as_str(),
            to.as_str()
        )));
    }
    Ok(())
}

pub fn validate_edit_card(
    pack: &ContentPack,
    name: &str,
    attached_to: Option<i32>,
) -> Result<CardDefId, AgentError> {
    let definition = validate_edit_card_name(pack, name)?;
    let card = &pack.row(definition).expect("registered card").definition;
    if card.types.is_instant_or_sorcery() {
        return Err(AgentError(format!(
            "game state edits: {name:?} cannot enter the battlefield"
        )));
    }
    match (card.has_subtype("Aura"), attached_to.is_some()) {
        (true, false) => Err(AgentError(
            "game state edits: an Aura requires attached_to".into(),
        )),
        (false, true) => Err(AgentError(
            "game state edits: attached_to requires an Aura".into(),
        )),
        _ => Ok(definition),
    }
}

impl Game {
    /// Rebuild the same live decision without executing actions or running SBAs.
    pub(crate) fn edit_game_state(&mut self, edits: &[GameStateEdit]) -> Result<(), AgentError> {
        if self.is_game_over() {
            return Err(AgentError("game state edits: game is over".into()));
        }
        if self.state.opening().is_some()
            || self.pending_choice.is_some()
            || self.state.suspended_decision.is_some()
        {
            return Err(AgentError(
                "game state edits require a decision outside opening and suspended choices".into(),
            ));
        }
        let space = self
            .action_space()
            .ok_or_else(|| AgentError("game state edits require a live decision".into()))?;
        let declaration = space.declarer();
        if space.actions.is_empty()
            || (declaration.is_none() && space.kind != ActionSpaceKind::Priority)
        {
            return Err(AgentError(
                "game state edits require Priority, DeclareAttacker or DeclareBlocker".into(),
            ));
        }
        if edits.is_empty() {
            return Ok(());
        }
        let mut edited = self.rollback_snapshot();
        let mut hand_refills = Vec::new();
        for edit in edits {
            edited.apply_game_state_edit(self, edit, &mut hand_refills)?;
        }
        for player in hand_refills {
            edited.replace_hand_card(self, player);
        }
        edited.assert_stack_consistent();
        edited.refresh_control();
        edited.check_added_auras(self.state.permanents.len())?;
        edited.refresh_visible_cards();
        edited.assert_library_knowledge();
        if let Some((role, player, focal)) = declaration {
            let completed = self
                .state
                .combat
                .as_ref()
                .expect("declaration has combat")
                .completed_declarers(role);
            edited.refresh_declaration(role, player, focal, completed)?;
        } else {
            let player = space.actions[0].player();
            edited.refresh_priority_actions(player);
        }
        *self = edited;
        Ok(())
    }

    fn refresh_declaration(
        &mut self,
        role: DeclarationKind,
        player: PlayerId,
        focal: PermanentId,
        mut completed_before: BTreeSet<PermanentId>,
    ) -> Result<(), AgentError> {
        let mut eligible = match role {
            DeclarationKind::Attackers => self.eligible_attackers(player),
            DeclarationKind::Blockers => self.eligible_blockers(player),
        };
        if !eligible.contains(&focal) {
            return Err(AgentError(
                "game state edits made the current declarer ineligible".into(),
            ));
        }
        let combat = self.state.combat.as_ref().expect("declaration has combat");
        let completed = combat.completed_declarers(role);
        // A blocker has still answered even if its attacker left combat.
        completed_before
            .retain(|id| !completed.contains(id) && self.permanent_object(*id).is_some());
        let combat = self.state.combat.as_mut().expect("declaration has combat");
        combat.detached_declarers.extend(completed_before);
        // An edit invalidates earlier interchangeability assumptions: keep
        // declined creatures answered without suppressing remaining copies.
        let declined = match role {
            DeclarationKind::Attackers => &mut combat.declined_attackers,
            DeclarationKind::Blockers => &mut combat.declined_blockers,
        };
        combat.detached_declarers.extend(declined.drain(..));
        eligible.retain(|id| {
            *id != focal && !completed.contains(id) && !combat.detached_declarers.contains(id)
        });
        let space = match role {
            DeclarationKind::Attackers => {
                combat.attackers_to_declare = eligible;
                self.declare_attacker_action_space(player, focal, &mut Default::default())
            }
            DeclarationKind::Blockers => {
                combat.blockers_to_declare = eligible;
                self.declare_blocker_action_space(player, focal)
            }
        };
        if space.actions.is_empty() {
            return Err(AgentError(
                "game state edits left the current declaration without legal actions".into(),
            ));
        }
        self.publish_action_space(space);
        Ok(())
    }

    fn check_added_auras(&self, first_added: usize) -> Result<(), AgentError> {
        // A later edit can remove the host or change what it can be enchanted by.
        for (index, row) in self.state.permanents.iter().enumerate().skip(first_added) {
            let id = PermanentId(index);
            let row = row.as_ref().expect("added permanent");
            if row.attached_to.is_some()
                && self.aura_attachment_illegal(id, &self.characteristics(id))
            {
                let card = &self.state[row.object];
                return Err(AgentError(format!(
                    "game state edits: added Aura {:?} has an illegal attachment",
                    card.name
                )));
            }
        }
        Ok(())
    }

    fn apply_game_state_edit(
        &mut self,
        original: &Game,
        edit: &GameStateEdit,
        hand_refills: &mut Vec<PlayerId>,
    ) -> Result<(), AgentError> {
        let seats = self.state.players.len();
        let live_permanent = |permanent| {
            let id = original.edit_permanent(permanent)?;
            if self.state.permanents[id].is_none() {
                return Err(AgentError(format!(
                    "game state edits: permanent {permanent} already moved in this batch"
                )));
            }
            Ok(id)
        };
        match *edit {
            GameStateEdit::MovePermanent { permanent, to } => {
                let id = live_permanent(permanent)?;
                self.quiet_move_permanent(id, to);
            }
            GameStateEdit::SetTapped { permanent, tapped } => {
                let id = live_permanent(permanent)?;
                self.state.set_tapped(id, tapped);
            }
            GameStateEdit::SetDamage { permanent, damage } => {
                if damage < 0 {
                    return Err(AgentError(
                        "game state edits: damage must be nonnegative".into(),
                    ));
                }
                let id = live_permanent(permanent)?;
                self.state.set_damage(id, damage);
            }
            GameStateEdit::SetCounters {
                permanent,
                counter,
                count,
            } => {
                if count < 0 {
                    return Err(AgentError(
                        "game state edits: counter count must be nonnegative".into(),
                    ));
                }
                let id = live_permanent(permanent)?;
                let current = self.state.permanents[id]
                    .as_ref()
                    .expect("live permanent")
                    .counter_count(counter);
                self.state.change_counters(id, counter, count - current);
            }
            GameStateEdit::SetLife { player, life } => {
                let player = edit_player(player, seats)?;
                *self.state.life_mut(player).expect("validated seat") = life;
            }
            GameStateEdit::CreateToken {
                ref key,
                controller,
                ready,
                tapped,
            } => {
                let controller = edit_player(controller, seats)?;
                validate_edit_token(key)?;
                let token = self
                    .prepare_token(key, controller, None)
                    .expect("validated token key");
                let appearance = self.latest_appearance(token).expect("new token");
                self.quiet_enter(appearance, controller, ready, tapped, None);
            }
            GameStateEdit::MoveToBattlefield {
                player,
                ref name,
                zone,
                controller,
                ready,
                tapped,
                attached_to,
            } => {
                let player = edit_player(player, seats)?;
                let definition = validate_edit_card(default_content_pack(), name, attached_to)?;
                let card = self
                    .edit_source_card(original, player, definition, zone)
                    .ok_or_else(|| {
                        AgentError(format!(
                            "game state edits: no {name:?} in player {}'s {}",
                            player.0,
                            zone.map_or("library, hand, exile, or graveyard", SourceZone::as_str)
                        ))
                    })?;
                let object = card.object;
                let owner = self.state[object].owner;
                let controller = edit_player(controller.unwrap_or(owner.0), seats)?;
                let host = attached_to
                    .map(|id| original.edit_attachment(id))
                    .transpose()?;
                if zone.is_none() && card.from == ZoneType::Hand {
                    hand_refills.push(player);
                }
                let appearance = self.latest_appearance(object).expect("selected card");
                self.quiet_depart(card, ZoneType::Battlefield);
                self.quiet_enter(appearance, controller, ready, tapped, host);
            }
            GameStateEdit::ClearHand { player } => {
                let player = edit_player(player, seats)?;
                hand_refills.retain(|&seat| seat != player);
                let hand: Vec<ObjectId> = self
                    .state
                    .zones
                    .zone_objects(ZoneType::Hand, player)
                    .to_vec();
                for object in hand {
                    let card = SourceCard {
                        object,
                        from: ZoneType::Hand,
                        preserve_hand_minimum: false,
                    };
                    let appearance = self.latest_appearance(object).expect("hand card");
                    self.quiet_depart(card, ZoneType::Library);
                    let arrival = self
                        .state
                        .mint_appearance(appearance, player, ZoneType::Library, false)
                        .arrival
                        .into_id();
                    self.state
                        .zones
                        .reposition(ZoneType::Library, player, arrival, 0);
                    self.capture_object_move(
                        arrival,
                        Some(ZoneType::Hand),
                        Some(ZoneType::Library),
                        player,
                    );
                }
                self.state.known_hand_mut(player).clear();
            }
            GameStateEdit::MoveCard {
                player,
                ref name,
                to,
                zone,
            } => {
                let player = edit_player(player, seats)?;
                validate_move_card_zones(to, zone)?;
                let definition = validate_edit_card_name(default_content_pack(), name)?;
                let to_zone = to.zone_type();
                let exclude = match to {
                    CardDestination::Hand => Some(SourceZone::Hand),
                    CardDestination::Graveyard => Some(SourceZone::Graveyard),
                    CardDestination::Exile => Some(SourceZone::Exile),
                    CardDestination::LibraryBottom => None,
                };
                let Some(card) =
                    self.edit_source_card_excluding(original, player, definition, zone, exclude)
                else {
                    if zone.is_none()
                        && exclude.is_some()
                        && self
                            .edit_source_card(original, player, definition, exclude)
                            .is_some()
                    {
                        return Ok(());
                    }
                    return Err(AgentError(format!(
                        "game state edits: no {name:?} in player {}'s {}",
                        player.0,
                        zone.map_or("library, hand, exile, or graveyard", SourceZone::as_str)
                    )));
                };
                let object = card.object;
                let from = card.from;
                if zone.is_none() && from == ZoneType::Hand {
                    hand_refills.push(player);
                }
                let appearance = self.latest_appearance(object).expect("selected card");
                let known = self.quiet_depart(card, to_zone);
                let arrival = self
                    .state
                    .mint_appearance(appearance, player, to_zone, false)
                    .arrival
                    .into_id();
                if to == CardDestination::LibraryBottom {
                    self.state
                        .zones
                        .reposition(ZoneType::Library, player, arrival, 0);
                } else if to == CardDestination::Hand {
                    let entered_definition = self.state[arrival].definition_id;
                    if known == Some(entered_definition) {
                        *self
                            .state
                            .known_hand_mut(player)
                            .entry(entered_definition)
                            .or_default() += 1;
                    }
                }
                self.capture_object_move(arrival, Some(from), Some(to_zone), player);
            }
        }
        Ok(())
    }

    /// An edited Aura's host: a permanent id, or a player id for an Aura
    /// that enchants a player (the observation's `attached_to` reference).
    fn edit_attachment(&self, id: i32) -> Result<AttachmentTarget, AgentError> {
        if let Some(seat) = self
            .state
            .players
            .iter()
            .position(|player| player.id.0 as i32 == id)
        {
            return Ok(AttachmentTarget::of_player(PlayerId(seat)));
        }
        let permanent = self.edit_permanent(id)?;
        Ok(AttachmentTarget::Permanent(
            self.permanent_object(permanent).expect("validated host"),
        ))
    }

    fn edit_permanent(&self, permanent: i32) -> Result<PermanentId, AgentError> {
        let id = self
            .state
            .permanents
            .iter()
            .position(|row| row.as_ref().is_some_and(|row| row.id.0 as i32 == permanent))
            .map(PermanentId)
            .ok_or_else(|| {
                AgentError(format!("game state edits: unknown permanent {permanent}"))
            })?;
        if self.is_phased_out(id) {
            return Err(AgentError(format!(
                "game state edits: permanent {permanent} is phased out"
            )));
        }
        Ok(id)
    }

    /// Search each original zone once, skipping appearances consumed by earlier edits.
    fn edit_source_card(
        &self,
        original: &Game,
        player: PlayerId,
        definition: CardDefId,
        requested: Option<SourceZone>,
    ) -> Option<SourceCard> {
        self.edit_source_card_excluding(original, player, definition, requested, None)
    }

    fn edit_source_card_excluding(
        &self,
        original: &Game,
        player: PlayerId,
        definition: CardDefId,
        requested: Option<SourceZone>,
        excluded: Option<SourceZone>,
    ) -> Option<SourceCard> {
        use SourceZone::{Exile, Graveyard, Hand, Library};

        let mut fallback = None;
        for (zone, from) in [
            (Library, ZoneType::Library),
            (Hand, ZoneType::Hand),
            (Exile, ZoneType::Exile),
            (Graveyard, ZoneType::Graveyard),
        ] {
            if requested.is_some_and(|wanted| wanted != zone)
                || excluded.is_some_and(|skip| skip == zone)
            {
                continue;
            }
            let objects = original.state.zones.zone_objects(from, player);
            let mut copies = objects
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, object)| {
                    let card = &original.state[object];
                    card.is_card()
                        && card.retained_base().0 == definition
                        && self.state.zones.zone_of(object) == Some(from)
                })
                .peekable();
            let Some(&(_, first)) = copies.peek() else {
                continue;
            };
            let mut card = SourceCard {
                object: first,
                from,
                preserve_hand_minimum: false,
            };
            match zone {
                Library => {
                    if let Some((_, object)) = copies.find(|&(index, object)| {
                        original.unmarked_library_card(player, object, objects.len() - 1 - index)
                    }) {
                        card.object = object;
                    }
                    return Some(card);
                }
                Hand if requested.is_none() => {
                    let known = self.state.players[player.0]
                        .known_hand
                        .get(&definition)
                        .copied()
                        .unwrap_or(0);
                    if copies.nth(known as usize).is_some() {
                        card.preserve_hand_minimum = true;
                        return Some(card);
                    }
                }
                Exile => {
                    if let Some((_, object)) =
                        copies.find(|&(_, object)| !self.marked_exiled_card(object))
                    {
                        card.object = object;
                        return Some(card);
                    }
                }
                Hand | Graveyard => return Some(card),
            }
            // Prefer graveyard to known hand, and known hand to marked exile.
            fallback.get_or_insert(card);
        }
        fallback
    }

    /// A return trigger can still remember an exiled card after going on the stack.
    fn marked_exiled_card(&self, object: ObjectId) -> bool {
        let remembers = |remembered: &[ObjectBinding]| {
            remembered.iter().any(|binding| binding.object == object)
        };
        self.state.object_counters.contains_key(&object)
            || self.play_grants_on(object).next().is_some()
            || self
                .state
                .exile_links
                .iter()
                .any(|link| link.exiled_object == object)
            || self
                .state
                .delayed_triggers
                .iter()
                .any(|trigger| remembers(&trigger.remembered))
            || self
                .state
                .pending_triggers
                .iter()
                .any(|trigger| remembers(&trigger.remembered))
            || self.state.stack_objects.iter().any(|item| {
                matches!(item, StackObject::TriggeredAbility(trigger) if remembers(&trigger.remembered))
            })
    }

    fn unmarked_library_card(&self, player: PlayerId, object: ObjectId, position: usize) -> bool {
        let known = &self.state.players[player.0].known_library;
        !self.state.library_order_pins[player.0].contains(&object)
            && !known.public.contains_key(&position)
            && !known.own.contains_key(&position)
            && !(position == 0 && self.looks_at_library_top(player))
    }

    fn replace_hand_card(&mut self, original: &Game, player: PlayerId) {
        // Replays use a random index in top-to-bottom order. Count new arrivals
        // when reading knowledge positions, then exclude them from the refill.
        let (unmarked, marked): (Vec<_>, Vec<_>) = self
            .library_from_top(player)
            .enumerate()
            .filter(|&(_, object)| original.state.zones.zone_of(object) == Some(ZoneType::Library))
            .partition(|&(position, object)| self.unmarked_library_card(player, object, position));
        let candidates = if unmarked.is_empty() {
            marked
        } else {
            unmarked
        };
        if candidates.is_empty() {
            return;
        }
        let (_, object) = candidates[self.state.rng_mut().gen_range(0..candidates.len())];
        let card = SourceCard {
            object,
            from: ZoneType::Library,
            preserve_hand_minimum: false,
        };
        let appearance = self.latest_appearance(object).expect("library card");
        let known = self.quiet_depart(card, ZoneType::Hand);
        let arrival = self
            .state
            .mint_appearance(appearance, player, ZoneType::Hand, false)
            .arrival
            .into_id();
        if let Some(definition) = known {
            *self
                .state
                .known_hand_mut(player)
                .entry(definition)
                .or_default() += 1;
        }
        self.capture_object_move(
            arrival,
            Some(ZoneType::Library),
            Some(ZoneType::Hand),
            player,
        );
    }

    fn quiet_depart(&mut self, card: SourceCard, to: ZoneType) -> Option<CardDefId> {
        let SourceCard {
            object,
            from,
            preserve_hand_minimum,
        } = card;
        let known = if preserve_hand_minimum {
            None
        } else {
            let entry = ZoneEntry {
                library_departure: if from == ZoneType::Library {
                    LibraryDeparture::Inspected
                } else {
                    LibraryDeparture::Unspecified
                },
                ..Default::default()
            };
            self.forget_zone_departure(object, Some(from), to, &entry)
        };
        if from == ZoneType::Exile {
            self.state
                .exile_links
                .retain(|link| link.exiled_object != object);
        }
        policy_history::expire_links(self, self.state[object].id, None);
        known
    }

    fn quiet_enter(
        &mut self,
        appearance: LatestAppearance,
        controller: PlayerId,
        ready: bool,
        tapped: bool,
        attached_to: Option<AttachmentTarget>,
    ) {
        let object = appearance.id();
        let from = self.state.zones.zone_of(object);
        let mut entry = ZoneEntry {
            tapped,
            attached_to,
            ..Default::default()
        };
        let face = self.state.entry_object(object).retained_base().1;
        if let Some(loyalty) = face
            .loyalty
            .filter(|&n| n > 0 && face.types.is_planeswalker())
        {
            entry.counters.change(CounterKind::Loyalty, loyalty);
        }
        if face.is_saga() {
            entry.counters.change(CounterKind::Lore, 1);
        }
        let arrival = self
            .state
            .mint_appearance(appearance, controller, ZoneType::Battlefield, false)
            .arrival
            .into_id();
        let entry_turn = if ready {
            0
        } else {
            self.state.turn.turn_number
        };
        self.install_permanent(arrival, controller, entry, entry_turn, !ready);
        self.capture_object_move(arrival, from, Some(ZoneType::Battlefield), controller);
    }

    fn quiet_move_permanent(&mut self, permanent: PermanentId, to: PermanentDestination) {
        let object = self
            .permanent_object(permanent)
            .expect("validated permanent");
        let appearance = self.latest_appearance(object).expect("live permanent");
        let lki = self
            .snapshot_departing_permanent(object)
            .expect("live permanent");
        let alias = lki.presentation_id;
        let shown = lki.definition_id.catalog_id();
        let row = &self.state[object];
        let id = row.id;
        let physical_card = row.is_card();
        let controller = lki.controller;
        let owner_knows_card = !row.is_face_down() || lki.owner == controller;

        self.remove_permanent_from_combat(permanent);
        if let Some(combat) = self.state.combat.as_mut() {
            combat.remove_defender(object);
        }
        let partner = self.retire_permanent(lki);
        self.end_effects_on(object);
        self.state.delayed_triggers_mut().retain(|trigger| {
            !matches!(trigger.event, DelayedTriggerEvent::Leaves { watched, .. } if watched == object)
        });
        self.state.exile_links.retain(|link| link.source != object);
        policy_history::expire_links(self, id, Some(alias));

        if physical_card {
            self.place_edited_card(appearance, to, controller, shown, owner_knows_card);
            if let Some(partner) = partner {
                self.place_edited_card(partner, to, controller, None, true);
            }
        } else {
            self.cease_object(appearance, Some(ZoneType::Battlefield), controller);
        }
    }

    fn place_edited_card(
        &mut self,
        appearance: LatestAppearance,
        to: PermanentDestination,
        controller: PlayerId,
        shown: Option<CardDefId>,
        owner_knows_card: bool,
    ) {
        let owner = self.state.entry_object(appearance.id()).owner;
        let zone = match to {
            PermanentDestination::Graveyard => ZoneType::Graveyard,
            PermanentDestination::Exile => ZoneType::Exile,
            PermanentDestination::LibraryBottom => ZoneType::Library,
        };
        let arrival = self
            .state
            .mint_appearance(appearance, owner, zone, false)
            .arrival
            .into_id();
        self.capture_object_move(arrival, Some(ZoneType::Battlefield), Some(zone), controller);
        if to == PermanentDestination::LibraryBottom {
            self.state.library_order_pins_mut(owner).insert(arrival);
            let bottom = self.state.zones.size(zone, owner) - 1;
            self.state.zones.reposition(zone, owner, arrival, 0);
            let definition = self.state[arrival].definition_id;
            let knowledge = self.state.known_library_mut(owner);
            // A hidden or changed face supplies no public fact about the
            // printing in the library. Only the controller may look at the
            // card represented by a face-down permanent.
            if shown == Some(definition) {
                knowledge.public.insert(bottom, definition);
                LibraryKnowledge::bound(&mut knowledge.public);
            }
            if owner_knows_card {
                knowledge.own.insert(bottom, definition);
                LibraryKnowledge::bound(&mut knowledge.own);
            }
        }
    }
}

#[cfg(test)]
mod tests;
