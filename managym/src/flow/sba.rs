// sba.rs
// State-based actions.

use crate::{
    experience::PresentationRule,
    flow::{
        decision::{EffectFrame, FrameCompletion},
        event::GameEvent,
        game::{Game, GameOutcome, GameProcedure, LossCauses},
        proposed_event::{EventBinding, EventCause, ProposedEvent},
        resolution::TargetingSource,
        statics::{Asker, Characteristics, LayerBoard},
    },
    state::{
        ability::{Ability, TargetSpec, TriggerCondition},
        card::StateBasedAction,
        effect::Modification,
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId},
        permanent::CounterKind,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

/// A stable board always depends on losses, zones, combat, counters and
/// damage. Some boards also inspect turn facts, tap state, mana or the stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SbaReads {
    BoardOnly,
    TurnOrStack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SbaProgress {
    Stable,
    Changed,
    Pending,
}

impl Game {
    /// Duplicate legendary names (layered `is_legendary` and `name`),
    /// grouped by controller in APNAP order.
    fn legend_groups(&self, board: &LayerBoard) -> Vec<Vec<ObjectId>> {
        if !board.multiple_legends {
            return Vec::new();
        }
        let mut groups = Vec::new();
        for player in [self.active_player(), self.non_active_player()] {
            let mut names = std::collections::BTreeMap::<&str, Vec<ObjectId>>::new();
            for id in self.iter_battlefield_permanents(player) {
                let characteristics = board.view(id);
                if characteristics.is_legendary
                    && !self.sba_exempt(characteristics, player, StateBasedAction::LegendRule)
                {
                    let permanent = self.state.permanents[id].as_ref().expect("battlefield");
                    names
                        .entry(&characteristics.name)
                        .or_default()
                        .push(permanent.object);
                }
            }
            groups.extend(names.into_values().filter(|objects| objects.len() > 1));
        }
        groups
    }

    /// CR 704.5y: of the Roles one player controls attached to the same
    /// permanent, every one but the newest.
    fn replaced_roles(&self, board: &LayerBoard) -> Vec<PermanentId> {
        if !board.has_auras {
            return Vec::new();
        }
        let mut roles: Vec<_> = board
            .iter()
            .filter(|(_, characteristics)| characteristics.has_subtype("Role"))
            .filter_map(|(id, _)| {
                let permanent = self.state.permanents[id].as_ref()?;
                let host = self.attached_permanent(id)?;
                Some((host, permanent.controller, permanent.timestamp, id))
            })
            .collect();
        roles.sort_unstable();
        roles
            .windows(2)
            .filter(|pair| (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1))
            .map(|pair| pair[0].3)
            .collect()
    }

    fn sba_exempt(
        &self,
        view: &Characteristics,
        controller: PlayerId,
        action: StateBasedAction,
    ) -> bool {
        view.exempt_sbas.contains(action)
            || self.player_has(
                controller,
                &crate::state::effect::Modification::StateBasedActionDoesntApply(action),
            )
    }

    pub(crate) fn protected_from_loss(&self, player: PlayerId) -> bool {
        self.player_has(player, &Modification::CantLoseAndOpponentsCantWin)
    }

    pub fn lose_game(&mut self, player: PlayerId) {
        if !self.is_game_over() && !self.protected_from_loss(player) {
            self.presentation_lost(player, None);
            let mut losses = [LossCauses::default(); 2];
            losses[player.0].instructed = true;
            self.finish_game(GameOutcome::Losses { losses });
        }
    }

    pub fn win_game(&mut self, winner: PlayerId) {
        if !self.is_game_over() && !self.protected_from_loss(PlayerId(1 - winner.0)) {
            self.finish_game(GameOutcome::Victory { winner });
        }
    }

    pub(super) fn finish_game(&mut self, outcome: GameOutcome) {
        if self.is_game_over() {
            return;
        }
        self.state.procedure = GameProcedure::Finished(outcome);

        // CR 708.9: reveal each face-down permanent's and spell's retained
        // printing, leaving the object face down.
        let reveals: Vec<_> = [PlayerId(0), PlayerId(1)]
            .into_iter()
            .flat_map(|player| self.state.zones.battlefield_objects(player))
            .copied()
            .chain(
                self.state
                    .stack_objects
                    .iter()
                    .filter_map(|item| match item {
                        StackObject::Spell(spell) => Some(spell.object),
                        _ => None,
                    }),
            )
            .filter_map(|id| {
                let object = &self.state[id];
                if !object.is_face_down() {
                    return None;
                }
                Some(GameEvent::CardRevealed {
                    owner: object.owner,
                    definition: object.retained_base().0.catalog_id()?,
                })
            })
            .collect();
        for reveal in reveals {
            self.emit(reveal);
        }
    }

    /// Evaluate both seats against the battlefield before applying this batch.
    fn commit_state_based_losses(&mut self) -> bool {
        let losses = std::array::from_fn(|seat| {
            let player = &self.state.players[seat];
            let causes = LossCauses {
                life_total: player.life <= 0
                    && !self.player_has(
                        PlayerId(seat),
                        &Modification::StateBasedActionDoesntApply(StateBasedAction::ZeroLife),
                    ),
                poison: player.counters.get(CounterKind::Poison) >= 10,
                deck_empty: player.drew_when_empty,
                ..Default::default()
            };
            if causes.any() && self.protected_from_loss(PlayerId(seat)) {
                Default::default()
            } else {
                causes
            }
        });
        // CR 704.5b considers draws only since the previous check.
        for seat in 0..2 {
            if self.state.players[seat].drew_when_empty {
                self.state.set_drew_when_empty(PlayerId(seat), false);
            }
        }
        if losses.iter().any(|causes| causes.any()) {
            for (seat, causes) in losses.iter().enumerate() {
                if !causes.any() {
                    continue;
                }
                let rule = if causes.life_total {
                    PresentationRule::ZeroLife
                } else if causes.deck_empty {
                    PresentationRule::EmptyLibrary
                } else {
                    PresentationRule::Poison
                };
                self.presentation_lost(PlayerId(seat), Some(rule));
            }
            self.finish_game(GameOutcome::Losses { losses });
            return true;
        }
        false
    }

    /// Perform one simultaneous batch, or suspend for required legend choices.
    /// Stabilization repeats changed batches before granting priority (CR 704.3).
    pub(crate) fn perform_state_based_actions(&mut self) -> SbaProgress {
        if self.state.stable_sba.is_some() && !self.is_game_over() {
            #[cfg(debug_assertions)]
            {
                let mut check = self.clone();
                check.state.transients_checked = false;
                debug_assert_eq!(check.check_state_based_actions(), SbaProgress::Stable);
                // Stable can still consume an empty draw or deathtouch mark,
                // or remove a defender. None may be pending on a quiet pass.
                debug_assert_eq!(check.state.writes(), self.state.writes());
            }
            return SbaProgress::Stable;
        }
        self.check_state_based_actions()
    }

    fn check_state_based_actions(&mut self) -> SbaProgress {
        self.remove_invalid_defenders();
        self.remove_noncreatures_from_combat();
        // Choose all legends before applying any of this simultaneous batch.
        // Terminal SBAs take precedence over asking a player who already lost.
        if self.is_game_over() {
            return SbaProgress::Stable;
        }
        if self.commit_state_based_losses() {
            return SbaProgress::Changed;
        }
        let board = self.layer_board();
        let groups = self.legend_groups(&board);
        if let Some(first) = groups.first() {
            let id = self.state.permanent_of(first[0]).expect("legend");
            let player = self.state.permanents[id]
                .as_ref()
                .expect("legend")
                .controller;
            self.suspend_rule_decision(crate::flow::decision::Decision::LegendRule {
                player,
                groups,
                keep: Vec::new(),
            });
            return SbaProgress::Pending;
        }
        let progress = self.perform_state_based_batch(&board, &[]);
        if progress == SbaProgress::Stable {
            let reads = if board.sba_reads_turn_or_stack() || !self.state.transients_checked {
                SbaReads::TurnOrStack
            } else {
                SbaReads::BoardOnly
            };
            self.state.stable_sba = Some(reads);
        }
        progress
    }

    pub(crate) fn perform_state_based_actions_with_legends(
        &mut self,
        keep: &[ObjectId],
    ) -> SbaProgress {
        let board = self.layer_board();
        let legend_losers: Vec<ObjectId> = self
            .legend_groups(&board)
            .into_iter()
            .flatten()
            .filter(|object| !keep.contains(object))
            .collect();
        self.perform_state_based_batch(&board, &legend_losers)
    }

    fn perform_state_based_batch(
        &mut self,
        board: &LayerBoard,
        legend_losers: &[ObjectId],
    ) -> SbaProgress {
        // Candidate discovery uses exact object identities. The mutable
        // storage slot is resolved only while inspecting the current object;
        // no later commit can accidentally follow a re-entered card.
        // CR 704.5aa joins this batch: it applies even to a permanent that
        // dies in the same check.
        let started_engines = self.start_engines(board);
        let mut has_non_aura_attachments = false;
        let mut has_opposing_counters = false;
        let mut has_deathtouch_damage = false;
        let replaced_roles = self.replaced_roles(board);
        let (candidates, events) = {
            let mut candidates = Vec::new();
            for (permanent_id, characteristics) in board.iter() {
                let permanent = self.state.permanents[permanent_id].as_ref().unwrap();
                has_non_aura_attachments |= permanent.attached_to.is_some()
                    && !(board.has_auras && characteristics.has_subtype("Aura"));
                has_opposing_counters |= !permanent.counters.is_empty()
                    && permanent.counter_count(CounterKind::PlusOnePlusOne) > 0
                    && permanent.counter_count(CounterKind::MinusOneMinusOne) > 0;
                has_deathtouch_damage |= permanent.deathtouch_damage;
                let creature = characteristics.is_creature();
                let planeswalker = characteristics.types.is_planeswalker();
                let zero_counters = (planeswalker
                    && permanent.counter_count(CounterKind::Loyalty) == 0
                    && !self.sba_exempt(
                        characteristics,
                        permanent.controller,
                        StateBasedAction::ZeroLoyalty,
                    ))
                    || (characteristics.types.is_battle()
                        && permanent.counter_count(CounterKind::Defense) == 0);
                // CR 704.5f/i/v. No supported battle has a pending defeat trigger.
                let rule = if creature && characteristics.toughness <= 0 {
                    PresentationRule::ZeroToughness
                } else if zero_counters && planeswalker {
                    PresentationRule::ZeroLoyalty
                } else if zero_counters {
                    PresentationRule::ZeroDefense
                } else if legend_losers.contains(&permanent.object) {
                    PresentationRule::LegendRule
                } else if board.has_auras
                    && self.aura_attachment_illegal(permanent_id, characteristics)
                {
                    PresentationRule::UnattachedAura
                } else if replaced_roles.contains(&permanent_id) {
                    PresentationRule::RoleRule
                } else if creature
                    && ((permanent.damage > 0 && permanent.damage >= characteristics.toughness)
                        || permanent.deathtouch_damage)
                {
                    // CR 704.5g/h: only lethal and deathtouch damage destroy.
                    PresentationRule::LethalDamage
                } else {
                    continue;
                };
                let Some(object_ref) = self.permanent_object(permanent_id) else {
                    continue;
                };
                candidates.push((object_ref, rule));
            }
            candidates.sort_unstable_by_key(|&(object, _)| object);

            let mut events: Vec<_> = candidates
                .iter()
                .map(|&(target, rule)| {
                    if rule == PresentationRule::LethalDamage {
                        ProposedEvent::Destroy {
                            target,
                            cause: EventCause::StateBasedAction,
                            cant_regenerate: false,
                        }
                    } else {
                        self.zone_move_proposal(target, ZoneType::Graveyard, Default::default())
                    }
                })
                .collect();
            events.extend(board.final_chapters.iter().filter_map(|&(id, last)| {
                let permanent = self.live_permanent(id);
                if permanent.counter_count(CounterKind::Lore) < i32::from(last)
                    || self.chapter_ability_pending(permanent.object)
                {
                    return None;
                }
                Some(ProposedEvent::Sacrifice {
                    target: self.permanent_object(id)?,
                })
            }));
            (candidates, events)
        };
        // CR 704.5h: expire the record once this batch has chosen its deaths,
        // before resolving any of them can change the board.
        if has_deathtouch_damage {
            self.state.clear_deathtouch_damage();
        }
        if !events.is_empty() {
            // Proposing drops what can't be destroyed (CR 702.12b), so only
            // the batch says what happens.
            let batch = self.event_batch(EventBinding::Deaths, events);
            if !batch.events.is_empty() {
                for pending in &batch.events {
                    // Chapter sacrifices follow the candidates and carry no rule.
                    if let Some(&(object, rule)) = candidates.get(pending.ordinal) {
                        self.presentation_rule(object, rule);
                    }
                }
                let mut frame = EffectFrame::new(self.active_player(), Vec::new());
                frame.batch = Some(batch);
                frame.completion = FrameCompletion::StateBased {
                    next: Box::new(FrameCompletion::Continue),
                };
                self.run_frame(frame);
                return if self.state.suspended_decision.is_some() {
                    SbaProgress::Pending
                } else {
                    SbaProgress::Changed
                };
            }
        }
        // With no departures the same battlefield still supplies both checks.
        let canceled = has_opposing_counters && self.annihilate_opposing_counters();
        // Canceling counters can change an attachment's layered subtypes.
        let detached = (has_non_aura_attachments || canceled) && self.detach_illegal_attachments();
        if self.remove_transient_objects() || detached || canceled || started_engines {
            SbaProgress::Changed
        } else {
            SbaProgress::Stable
        }
    }

    /// CR 704.5q. A batch with departures calls this at commit, after
    /// capturing the pre-batch battlefield (CR 704.8).
    pub(super) fn annihilate_opposing_counters(&mut self) -> bool {
        let pairs: Vec<(PermanentId, i32)> = self
            .state
            .permanents
            .iter()
            .enumerate()
            .filter_map(|(index, permanent)| {
                let permanent = permanent.as_ref()?;
                let pairs = permanent
                    .counter_count(CounterKind::PlusOnePlusOne)
                    .min(permanent.counter_count(CounterKind::MinusOneMinusOne));
                (pairs > 0).then_some((PermanentId(index), pairs))
            })
            .collect();
        for &(id, pairs) in &pairs {
            self.state
                .change_counters(id, CounterKind::PlusOnePlusOne, -pairs);
            self.state
                .change_counters(id, CounterKind::MinusOneMinusOne, -pairs);
        }
        !pairs.is_empty()
    }

    pub(crate) fn finish_state_based_batch(&mut self) -> bool {
        let detached = self.detach_illegal_attachments();
        self.remove_transient_objects() || detached
    }

    /// CR 506.4: a permanent that stops being a creature is removed from
    /// combat (Purphoros, God of the Forge below five devotion).
    fn remove_noncreatures_from_combat(&mut self) {
        let Some(combat) = self.state.combat.as_ref() else {
            return;
        };
        let has_members = combat.attackers().next().is_some()
            || combat.attacker_to_blockers.values().any(|b| !b.is_empty())
            || !combat.orphaned_blockers.is_empty();
        if !has_members {
            return;
        }
        let departed: Vec<PermanentId> = self.with_layer_board(|board| {
            let Some(combat) = self.state.combat.as_ref() else {
                return Vec::new();
            };
            combat
                .attackers()
                .chain(combat.attacker_to_blockers.values().flatten().copied())
                .chain(combat.orphaned_blockers.iter().copied())
                .filter(|&id| board.get(id).is_some_and(|view| !view.is_creature()))
                .collect()
        });
        for id in departed {
            self.remove_permanent_from_combat(id);
        }
    }

    fn detach_illegal_attachments(&mut self) -> bool {
        // CR 704.5n, 704.5p, 301.5c — An attached permanent that is not an
        // Aura becomes unattached and stays on the battlefield unless it is a
        // noncreature Equipment attached to a creature: Equipment whose
        // creature is gone or no longer a creature, an animated Equipment,
        // and a former Aura alike (all read from layered characteristics).
        let attached: Vec<PermanentId> = (0..self.state.permanents.len())
            .map(PermanentId)
            .filter(|&id| {
                self.state.permanents[id]
                    .as_ref()
                    .is_some_and(|permanent| permanent.attached_to.is_some())
            })
            .collect();
        // Earlier actions of this batch may have moved permanents, so reading
        // layered views rebuilds the board; skip it when nothing is attached.
        let detached: Vec<PermanentId> = if attached.is_empty() {
            Vec::new()
        } else {
            let board = self.layer_board();
            attached
                .into_iter()
                .filter(|&id| {
                    let Some(view) = board.get(id) else {
                        return false;
                    };
                    !view.has_subtype("Aura")
                        && !(view.has_subtype("Equipment")
                            && !view.is_creature()
                            && self
                                .attached_creature(id)
                                .is_some_and(|target| !self.protected_from_permanent(target, id)))
                })
                .collect()
        };
        let performed = !detached.is_empty();
        for permanent_id in detached {
            if let Some(permanent) = self.state.permanents[permanent_id].as_mut() {
                permanent.attached_to = None;
            }
        }
        performed
    }

    fn remove_transient_objects(&mut self) -> bool {
        if self.state.transients_checked {
            return false;
        }
        // CR 704.5d-e — A token in a zone other than the battlefield, or a
        // spell copy outside the stack, ceases to exist. A prepared copy stays
        // in exile while its battlefield source keeps it prepared.
        // This runs after the move to the graveyard, so death triggers from
        // tokens have already been enqueued.
        let mut tokens_to_remove = Vec::new();
        let mut has_prepared_copy = false;
        // Both rosters, including sideboards, occupy the immutable card prefix.
        let first_created = self.state.cards.len();
        let created = self
            .state
            .zones
            .latest()
            .skip(first_created)
            .zip(&self.state.objects[first_created..]);
        for (object_id, object) in created {
            let zone = self.state.zones.zone_of(object_id);
            let ceases = match object.kind() {
                ObjectKind::Card | ObjectKind::Emblem => false,
                ObjectKind::Token => !matches!(zone, Some(ZoneType::Battlefield) | None),
                ObjectKind::Copy if zone == Some(ZoneType::Exile) => {
                    let prepared = self.preparation_source(object_id).is_some();
                    has_prepared_copy |= prepared;
                    !prepared
                }
                ObjectKind::Copy => !matches!(zone, Some(ZoneType::Stack) | None),
            };
            if ceases {
                tokens_to_remove.push((object_id, object.owner));
            }
        }
        let mut performed = false;
        for (object_id, owner) in tokens_to_remove {
            let Some(appearance) = self.latest_appearance(object_id) else {
                continue;
            };
            let from = self.state.zones.zone_of(object_id);
            match from {
                Some(ZoneType::Library) => {
                    self.state.forget_library_appearance(owner, object_id);
                    self.state.library_order_pins_mut(owner).remove(&object_id);
                    // A token's departure is public. Shift known positions at
                    // that position without forgetting unrelated identities.
                    let position = self
                        .library_from_top(owner)
                        .position(|object| object == object_id)
                        .unwrap();
                    self.state
                        .known_library_mut(owner)
                        .remove_position(position);
                }
                Some(ZoneType::Hand) => {
                    self.forget_hand_card(owner, Some(self.state[object_id].definition_id));
                }
                _ => {}
            }
            self.cease_object(appearance, from, owner);
            self.assert_library_knowledge();
            performed = true;
        }

        // A copy can lose its preparation without moving to another zone.
        self.state.transients_checked = !performed && !has_prepared_copy;
        performed
    }

    /// Whether a chapter ability of this Saga has triggered and not yet left
    /// the stack: waiting to be put on it, or on it.
    fn chapter_ability_pending(&self, saga: ObjectId) -> bool {
        let object = self.state.live(saga);
        let is_chapter = |object_id, source_ref, inline: &Option<_>, index: usize| {
            object_id == Some(saga)
                && source_ref == object
                && inline.is_none()
                && matches!(
                    self.state[saga].abilities.get(index),
                    Some(Ability::Triggered {
                        condition: TriggerCondition::Chapter { .. },
                        ..
                    })
                )
        };
        self.state.pending_triggers.iter().any(|trigger| {
            is_chapter(
                trigger.source_object(),
                trigger.source_ref(),
                &trigger.inline,
                trigger.ability_index,
            )
        }) || self.state.stack_objects.iter().any(|item| {
            matches!(item, StackObject::TriggeredAbility(ability) if is_chapter(
                ability.source_object(),
                ability.source_ref(),
                &ability.inline,
                ability.ability_index,
            ))
        })
    }

    /// Whether the Aura `source` with `enchant` can enchant `player`
    /// (CR 303.4, 702.5d); protection from it forbids that (CR 702.16c).
    pub(crate) fn can_enchant_player(
        &self,
        player: PlayerId,
        enchant: &TargetSpec,
        source: &TargetingSource,
    ) -> bool {
        !self.player_protected_from(player, source)
            && enchant.matches_player(source.controller, player)
    }

    /// Whether something that is an Aura now (its layered `view`) is
    /// unattached, attached to itself or to an object its enchant ability
    /// doesn't allow, has lost that ability, or is also a creature
    /// (CR 303.4d, 704.5m).
    pub(super) fn aura_attachment_illegal(
        &self,
        aura: PermanentId,
        view: &Characteristics,
    ) -> bool {
        if !view.has_subtype("Aura") {
            return false;
        }
        if view.is_creature() {
            return true;
        }
        let Some(permanent) = self.state.permanents[aura].as_ref() else {
            return false;
        };
        let enchant = view.enchant(&self.state[permanent.object]);
        let Some(enchant) = enchant else {
            return true;
        };
        if let Some(player) = permanent.attached_player() {
            let source = TargetingSource::layered(permanent.controller, view);
            return !self.can_enchant_player(player, enchant, &source);
        }
        !self.attached_permanent(aura).is_some_and(|object| {
            object != aura
                && !self.protected_from_permanent(object, aura)
                && enchant.permanent_clause().is_some_and(|clause| {
                    self.permanent_matches_clause(
                        object,
                        clause,
                        permanent.controller,
                        Asker::Source(permanent.object),
                    )
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::{
        agent::observation::Observation,
        flow::{
            decision::EffectFrame,
            event::GameEvent,
            game::{Game, GameOutcome},
            proposed_event::ZoneEntry,
            sba::SbaProgress,
        },
        state::{
            ability::Effect,
            card::{
                CardType, Keyword, Keywords, PrintedCharacteristics, StateBasedAction,
                StaticAbility, StaticScope,
            },
            effect::{EffectDuration, Modification},
            game_object::{Object, ObjectKind, PermanentId, PlayerId},
            permanent::CounterKind,
            player::{DecklistDisclosure, PlayerConfig},
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    #[test]
    fn terminal_face_down_reveals_show_only_battlefield_printings_to_both_viewers() {
        let seats = [PlayerId(0), PlayerId(1)];
        for instruction in [
            None,
            Some((seats[0], Effect::WinGame)),
            Some((seats[1], Effect::LoseGame)),
        ] {
            let mut game = Game::new(
                vec![
                    PlayerConfig::new("p0", [("Forest".into(), 30)].into()),
                    PlayerConfig::new("p1", [("Island".into(), 30)].into()),
                ],
                708_009,
                false,
            );
            game.keep_opening_hands();
            game.state.disclosure = DecklistDisclosure::Open;
            let manifests = [
                (seats[0], seats[0]),
                (seats[0], seats[1]),
                (seats[1], seats[1]),
            ]
            .map(|(owner, controller)| {
                let card = game.library_from_top(owner).next().unwrap();
                let definition = game.state[card].definition_id;
                let object = game.manifest(card, controller);
                (object, owner, definition)
            });
            let phased = game.lookup_current_permanent(manifests[2].0).unwrap();
            game.phase_out([phased]);
            let hidden = seats.map(|owner| {
                let top = game.library_from_top(owner).next().unwrap();
                let exile = game
                    .move_object_with_entry(
                        game.latest_appearance(top).unwrap(),
                        ZoneType::Exile,
                        ZoneEntry {
                            face_down: true,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .arrival
                    .into_id();
                let hand = game.state.zones.zone_objects(ZoneType::Hand, owner)[0];
                let library = game.library_from_top(owner).next().unwrap();
                [hand, library, exile]
            });
            let before = seats.map(|viewer| Observation::for_player(&game, viewer));
            assert!(!game.sees_printing(manifests[2].0, seats[0]));
            assert!(!game.sees_printing(manifests[0].0, seats[1]));
            game.take_observation_events();

            if let Some((player, effect)) = instruction {
                game.run_frame(EffectFrame::new(player, vec![effect]));
            } else {
                game.scenario_set_life(seats[1], 0);
                game.tick().unwrap();
            }
            assert!(game.is_game_over());
            assert_eq!(game.winner_index(), Some(0));
            assert!(game.is_phased_out(phased));
            let events = game.take_observation_events();
            assert_eq!(
                events
                    .iter()
                    .filter_map(|event| match event {
                        GameEvent::CardRevealed { owner, definition } =>
                            Some((*owner, *definition)),
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
                manifests.map(|(_, owner, definition)| (owner, definition))
            );
            assert!(!events
                .iter()
                .any(|event| matches!(event, GameEvent::AbilityTriggered { .. })));

            for viewer in seats {
                let opponent = 1 - viewer.0;
                let observation = Observation::for_player(&game, viewer);
                for (object, _, definition) in manifests {
                    let public_id = game.observed_object_id(object).0 as i32;
                    let row = observation
                        .agent_permanents
                        .iter()
                        .chain(&observation.opponent_permanents)
                        .find(|row| row.id == public_id)
                        .unwrap();
                    assert_eq!(row.registry_key, definition.0 as i32);
                    assert!(row.face_down);
                    assert!(row.characteristics.name.is_empty());
                    assert_eq!(
                        (row.characteristics.power, row.characteristics.toughness),
                        (2, 2)
                    );
                }
                assert!(observation.opponent_cards.is_empty());
                for object in hidden[opponent] {
                    let reference = game.visible_reference(object, viewer);
                    assert!(reference.definition.is_none() && reference.object.is_none());
                }
                let opposing_printing = [manifests[0].2, manifests[2].2][opponent];
                let previously_unseen = before[viewer.0].opponent.unseen_counts.as_ref().unwrap();
                let unseen = observation.opponent.unseen_counts.as_ref().unwrap();
                assert_eq!(
                    unseen[&opposing_printing.0],
                    previously_unseen[&opposing_printing.0] - 1
                );
                let (name, count) = if opponent == 0 {
                    ("Forest", 2)
                } else {
                    ("Island", 1)
                };
                assert_eq!(
                    game.known_decklist(viewer).unwrap().known_main,
                    BTreeMap::from([(name.to_string(), count)])
                );
            }
            game.finish_game(GameOutcome::Victory { winner: seats[1] });
            assert_eq!(game.winner_index(), Some(0));
            assert!(game.take_observation_events().is_empty());
        }
    }

    #[test]
    fn terminal_face_down_reveals_wait_for_an_outcome_when_loss_is_prevented() {
        let protected = PlayerId(0);
        let opponent = PlayerId(1);
        let mut game = Game::new(
            vec![
                PlayerConfig::new(
                    "p0",
                    [("Herald of Eternal Dawn".into(), 4), ("Forest".into(), 26)].into(),
                ),
                PlayerConfig::new("p1", [("Island".into(), 30)].into()),
            ],
            708_009,
            false,
        );
        game.keep_opening_hands();
        game.scenario_force_battlefield(protected, "Herald of Eternal Dawn", false)
            .unwrap();
        let card = game.library_from_top(protected).next().unwrap();
        let manifest = game.manifest(card, protected);
        game.take_observation_events();

        game.lose_game(protected);
        game.win_game(opponent);
        game.scenario_set_life(protected, 0);
        game.tick().unwrap();
        assert!(!game.is_game_over());
        assert!(!game.sees_printing(manifest, opponent));
        assert!(!game
            .take_observation_events()
            .iter()
            .any(|event| { matches!(event, GameEvent::CardRevealed { .. }) }));
    }

    #[test]
    fn one_sba_check_detaches_cancels_counters_and_removes_a_token() {
        use crate::state::game_object::AttachmentTarget;

        let deck = BTreeMap::from([("Swamp".to_string(), 40)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            490,
            false,
        );
        game.keep_opening_hands();
        let player = PlayerId(0);
        let land = game
            .scenario_force_battlefield(player, "Swamp", true)
            .unwrap();
        let permanent = game.state.permanents[land].as_mut().unwrap();
        permanent.attached_to = Some(AttachmentTarget::of_player(player));
        permanent.change_counters(CounterKind::PlusOnePlusOne, 3);
        permanent.change_counters(CounterKind::MinusOneMinusOne, 2);
        let token = game.prepare_token("token.ally", player, None).unwrap();
        game.state.place_object(token, player, ZoneType::Graveyard);

        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        let survivor = game.live_permanent(land);
        assert_eq!(survivor.attached_to, None);
        assert_eq!(survivor.counter_count(CounterKind::PlusOnePlusOne), 1);
        assert_eq!(survivor.counter_count(CounterKind::MinusOneMinusOne), 0);
        assert_eq!(game.state.live(token), None);
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
    }

    #[test]
    fn quiet_priority_and_state_based_losses_on_separate_forks() {
        let mut game = zero_loyalty_fixture();
        let player = game.active_player();
        assert!(game.stabilize_before_priority().is_none());
        let mut fork = game.clone();

        game.pass_priority(player);
        assert!(game.state.stable_sba.is_some());
        let before = game.state.deterministic_hash();
        assert!(game.stabilize_before_priority().is_none());
        assert_eq!(game.state.deterministic_hash(), before);

        *fork.state.life_mut(player).unwrap() = 0;
        assert!(fork.stabilize_before_priority().is_none());
        assert!(fork.state.loss(player.0).unwrap().life_total);
        assert!(!game.is_game_over());
    }

    fn quiet_board_with(name: &str) -> Game {
        let deck = BTreeMap::from([(name.to_owned(), 4), ("Mountain".to_owned(), 36)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            704,
            false,
        );
        game.keep_opening_hands();
        game
    }

    #[test]
    fn quiet_counter_board_survives_mana_and_stack_writes_until_the_counter_changes() {
        let player = PlayerId(0);
        let mut game = quiet_board_with("Wall of Omens");
        let mountain = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        let card = game
            .state
            .latest_objects()
            .find_map(|(id, card)| {
                (card.owner == player && card.name == "Wall of Omens").then_some(id)
            })
            .unwrap();
        let wall = game.move_object(card, ZoneType::Battlefield);
        let wall = game.lookup_current_permanent(wall).unwrap();
        game.collect_waiting_triggers();
        assert!(game.flush_triggers().is_none());
        let trigger = game.state.stack_objects.last().unwrap().id();

        game.state
            .change_counters(wall, CounterKind::PlusOnePlusOne, 1);
        game.state.mark_damage(wall, 4, false);
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        assert!(game.state.tap(mountain));
        game.state
            .mana_pool_mut(player)
            .add(&crate::state::mana::Mana::parse("R"), None);
        assert!(game.remove_stack_ability(trigger).is_some());
        assert!(game.state.stable_sba.is_some());
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);

        game.state
            .change_counters(wall, CounterKind::PlusOnePlusOne, -1);
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.permanent_object(wall).is_none());
    }

    #[test]
    fn quiet_board_rechecks_a_tap_dependent_layer() {
        let mut game = quiet_board_with("Paradise Druid");
        let druid = game
            .scenario_force_battlefield(PlayerId(0), "Paradise Druid", true)
            .unwrap();
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        assert!(game.state.tap(druid));
        assert!(game.state.stable_sba.is_none());
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        assert!(!game.characteristics(druid).keywords.has(Keyword::Hexproof));
    }

    #[test]
    fn quiet_board_rechecks_an_aura_subtype_gained_in_layer_four() {
        let player = PlayerId(0);
        let mut game = quiet_board_with("Gray Ogre");
        let ogre = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);

        let affected = game.affected_permanent(ogre).unwrap();
        game.apply_continuous(
            None,
            player,
            [affected],
            Modification::AddSubtypes(vec!["Aura".into()]),
            EffectDuration::EndOfTurn,
        );
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.permanent_object(ogre).is_none());
    }

    #[test]
    fn quiet_saga_is_sacrificed_when_its_last_chapter_leaves_the_stack() {
        use crate::flow::proposed_event::{CounterProvenance, EventCause, ProposedEvent};

        let name = "Leaves from the Vine";
        let mut game = quiet_board_with(name);
        let saga = game
            .scenario_force_battlefield(PlayerId(0), name, true)
            .unwrap();
        // Start just before chapter III so the only trigger is the last one.
        game.state.change_counters(saga, CounterKind::Lore, 2);
        assert!(game.apply_immediate_event(ProposedEvent::CounterChange {
            provenance: CounterProvenance::new(EventCause::TurnAction),
            target: game.permanent_object(saga).unwrap(),
            kind: CounterKind::Lore,
            delta: 1,
            by: Some(PlayerId(0)),
        }));
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 1);
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        let mut pending = game.clone();
        pending.state.pending_triggers_mut().clear();
        assert_eq!(pending.perform_state_based_actions(), SbaProgress::Changed);
        assert!(pending.permanent_object(saga).is_none());

        assert!(game.flush_triggers().is_none());
        assert_eq!(game.state.stack_objects.len(), 1);
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        // Isolate the stack write from any effects the ability could resolve.
        game.state.stack_objects_mut().pop().unwrap();
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.permanent_object(saga).is_none());
    }

    #[test]
    fn quiet_mana_payment_rechecks_lethal_damage_when_mana_grants_indestructible() {
        use crate::state::mana::Mana;

        let player = PlayerId(0);
        let ozai = "Ozai, the Phoenix King";
        let mut game = quiet_board_with(ozai);
        let land = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        game.state.tap(land);
        *game.state.mana_pool_mut(player) = Mana::parse("RRRRRR").into();
        assert!(game.state.stable_sba.is_some());
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);

        let king = game.scenario_force_battlefield(player, ozai, true).unwrap();
        game.state.mark_damage(king, 7, false);
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        let mut paid = game.clone();
        *paid.state.mana_pool_mut(player) = Mana::parse("RRRRR").into();
        assert_eq!(paid.perform_state_based_actions(), SbaProgress::Changed);
        assert!(paid.permanent_object(king).is_none());
        assert!(game.permanent_object(king).is_some());
    }

    #[test]
    fn cr_704_5h_expiring_the_record_is_not_a_state_based_action() {
        let deck = BTreeMap::from([
            ("Darksteel Colossus".to_string(), 4),
            ("Swamp".to_string(), 32),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            704_505,
            false,
        );
        game.keep_opening_hands();
        let colossus = game
            .scenario_force_battlefield(PlayerId(0), "Darksteel Colossus", false)
            .unwrap();
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        game.state.mark_damage(colossus, 1, true);

        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        let survivor = game.state.permanents[colossus].as_ref().unwrap();
        assert_eq!(survivor.damage, 1);
        assert!(!survivor.deathtouch_damage);

        game.state.mark_damage(colossus, 0, true);
        assert!(
            !game.state.permanents[colossus]
                .as_ref()
                .unwrap()
                .deathtouch_damage
        );
    }

    #[test]
    fn cr_702_12b_indestructible_lethal_damage_leaves_the_board_stable() {
        use crate::experience::PresentationRule;

        let mut game = quiet_board_with("Gray Ogre");
        let player = PlayerId(0);
        let survivor = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let dying = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let affected = game.affected_permanent(survivor).unwrap();
        game.apply_continuous(
            None,
            player,
            [affected],
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            EffectDuration::EndOfTurn,
        );
        game.state.change_counters(survivor, CounterKind::Shield, 1);
        game.enable_presentation();
        for id in [survivor, dying] {
            game.state.mark_damage(id, 2, false);
        }
        let ids = [survivor, dying].map(|id| game.permanent_object(id).unwrap());
        let [kept, died] = ids.map(|object| game.object_event_ref(object).unwrap());

        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        let rules = game.presentation.as_ref().unwrap().rules.clone();
        assert!(rules.contains(&(died, PresentationRule::LethalDamage)));
        assert!(!rules.iter().any(|(reference, _)| *reference == kept));

        // The lethal damage stays marked and proposes nothing.
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        let writes = game.state.writes();
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        assert_eq!(game.state.writes(), writes);
        assert_eq!(
            game.live_permanent(survivor)
                .counter_count(CounterKind::Shield),
            1
        );
    }

    fn zero_loyalty_fixture() -> Game {
        let deck = BTreeMap::from([
            ("Sanctum Lurker".to_string(), 4),
            ("The Theorist, Jace Beleren".to_string(), 4),
            ("Jace, Reality Sculptor".to_string(), 4),
            ("Swamp".to_string(), 28),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            430_002,
            false,
        );
        game.keep_opening_hands();
        game
    }

    fn set_zero_loyalty(game: &mut Game, walker: PermanentId) {
        let current = game.state.permanents[walker]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Loyalty);
        if current != 0 {
            game.state.permanents[walker]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Loyalty, -current);
        }
    }

    #[test]
    fn command_zone_emblem_projects_zero_loyalty_exemption_to_controllers_planeswalkers() {
        let mut game = zero_loyalty_fixture();
        let own_walker = game
            .scenario_force_battlefield(PlayerId(0), "The Theorist, Jace Beleren", false)
            .unwrap();
        let opp_walker = game
            .scenario_force_battlefield(PlayerId(1), "The Theorist, Jace Beleren", false)
            .unwrap();
        set_zero_loyalty(&mut game, own_walker);
        set_zero_loyalty(&mut game, opp_walker);

        let id = game.state.id_gen_mut().next_id();
        let mut printed = PrintedCharacteristics::default();
        printed.name = "Emblem — Test".into();
        printed.statics = vec![StaticAbility::continuous(
            StaticScope::you_control(CardPredicate::card_type(CardType::Planeswalker)),
            None,
            vec![Modification::StateBasedActionDoesntApply(
                StateBasedAction::ZeroLoyalty,
            )],
        )];
        let emblem = Object::from_definition(
            id,
            PlayerId(0),
            crate::state::card::CardDefId(0),
            std::sync::Arc::new(printed),
            ObjectKind::Emblem,
        );
        let object = game.add_object(emblem);
        game.state
            .place_object(object, PlayerId(0), ZoneType::Command);

        assert!(game
            .characteristics(own_walker)
            .exempt_sbas
            .contains(StateBasedAction::ZeroLoyalty));
        assert!(!game
            .characteristics(opp_walker)
            .exempt_sbas
            .contains(StateBasedAction::ZeroLoyalty));
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.state.permanents[own_walker].is_some());
        assert!(game.state.permanents[opp_walker].is_none());
    }

    #[test]
    fn temporary_zero_loyalty_exemption_applies_only_to_its_permanent() {
        let mut game = zero_loyalty_fixture();
        let controller = PlayerId(0);
        let exempt = game
            .scenario_force_battlefield(controller, "The Theorist, Jace Beleren", false)
            .unwrap();
        let other = game
            .scenario_force_battlefield(controller, "Jace, Reality Sculptor", false)
            .unwrap();
        for walker in [exempt, other] {
            set_zero_loyalty(&mut game, walker);
        }
        let affected = game.affected_permanent(exempt).unwrap();
        game.apply_continuous(
            None,
            controller,
            [affected],
            Modification::StateBasedActionDoesntApply(StateBasedAction::ZeroLoyalty),
            EffectDuration::EndOfTurn,
        );
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.state.permanents[exempt].is_some());
        assert!(game.state.permanents[other].is_none());
    }

    #[test]
    fn zero_loyalty_exemption_follows_layers_for_ability_loss_and_phasing() {
        let mut game = zero_loyalty_fixture();
        let lurker = game
            .scenario_force_battlefield(PlayerId(0), "Sanctum Lurker", false)
            .unwrap();
        let walker = game
            .scenario_force_battlefield(PlayerId(0), "The Theorist, Jace Beleren", false)
            .unwrap();
        set_zero_loyalty(&mut game, walker);

        // Removing the planeswalker's own abilities keeps Sanctum Lurker's exemption.
        let affected_walker = game.affected_permanent(walker).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_walker],
            Modification::LoseAllAbilities,
            EffectDuration::EndOfTurn,
        );
        assert!(game
            .characteristics(walker)
            .exempt_sbas
            .contains(StateBasedAction::ZeroLoyalty));
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
        assert!(game.state.permanents[walker].is_some());

        // Phasing out Sanctum Lurker removes its static ability from layers.
        game.phase_out([lurker]);
        assert!(!game
            .characteristics(walker)
            .exempt_sbas
            .contains(StateBasedAction::ZeroLoyalty));
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.state.permanents[walker].is_none());

        // Removing abilities from Sanctum Lurker in layer 6 also removes the exemption.
        let mut game = zero_loyalty_fixture();
        let lurker = game
            .scenario_force_battlefield(PlayerId(0), "Sanctum Lurker", false)
            .unwrap();
        let walker = game
            .scenario_force_battlefield(PlayerId(0), "The Theorist, Jace Beleren", false)
            .unwrap();
        set_zero_loyalty(&mut game, walker);
        let affected_lurker = game.affected_permanent(lurker).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_lurker],
            Modification::LoseAllAbilities,
            EffectDuration::EndOfTurn,
        );
        assert!(!game
            .characteristics(walker)
            .exempt_sbas
            .contains(StateBasedAction::ZeroLoyalty));
        assert_eq!(game.perform_state_based_actions(), SbaProgress::Changed);
        assert!(game.state.permanents[walker].is_none());
    }

    #[test]
    fn legend_rule_exemption_projects_per_permanent_through_layers() {
        let deck = std::collections::BTreeMap::from([
            ("Island".to_string(), 30),
            ("Sakashima of a Thousand Faces".to_string(), 4),
            ("Rhys the Redeemed".to_string(), 4),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("P1", deck.clone()),
                PlayerConfig::new("P2", deck),
            ],
            202,
            false,
        );
        let sakashima = game
            .scenario_force_battlefield(PlayerId(0), "Sakashima of a Thousand Faces", false)
            .unwrap();
        let own_a = game
            .scenario_force_battlefield(PlayerId(0), "Rhys the Redeemed", false)
            .unwrap();
        let own_b = game
            .scenario_force_battlefield(PlayerId(0), "Rhys the Redeemed", false)
            .unwrap();
        let opp_a = game
            .scenario_force_battlefield(PlayerId(1), "Rhys the Redeemed", false)
            .unwrap();
        game.scenario_force_battlefield(PlayerId(1), "Rhys the Redeemed", false)
            .unwrap();

        assert!(game
            .characteristics(own_a)
            .exempt_sbas
            .contains(StateBasedAction::LegendRule));
        assert!(game
            .characteristics(own_b)
            .exempt_sbas
            .contains(StateBasedAction::LegendRule));
        assert!(!game
            .characteristics(opp_a)
            .exempt_sbas
            .contains(StateBasedAction::LegendRule));
        // Only the opponent has a legend group; controller's Rhys pair is exempt.
        assert_eq!(game.legend_groups(&game.layer_board()).len(), 1);

        // Removing Sakashima's abilities in layer 6 restores the legend rule for P0 too.
        let affected = game.affected_permanent(sakashima).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::LoseAllAbilities,
            EffectDuration::EndOfTurn,
        );
        assert!(!game
            .characteristics(own_a)
            .exempt_sbas
            .contains(StateBasedAction::LegendRule));
        assert_eq!(game.legend_groups(&game.layer_board()).len(), 2);
    }
}
