// damage.rs
// Damage application, life changes, and cleanup.

use crate::{
    flow::{
        event::{CombatPlayerHit, DamageTarget, EventSubject, GameEvent},
        game::Game,
        proposed_event::{EventResult, ProposedDamageTarget, ProposedEvent},
        statics::Asker,
    },
    state::{
        ability::{DelayedExpiry, Whose},
        card::{Keyword, Keywords, StaticAbility},
        effect::Modification,
        game_object::{ObjectId, PermanentId, PlayerId},
        permanent::CounterKind,
        predicate::CardPredicate,
    },
};

/// Life a lifelink source's damage gains its controller, committed by the
/// damage's simultaneous batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LifelinkGain {
    pub source: ObjectId,
    pub controller: PlayerId,
    pub amount: i32,
}

impl Game {
    /// CR 119.9, 120.3f: one gain per source across simultaneous recipients.
    /// Compute these results after damage prevention but before committing any
    /// member, so a gain's replacement choice also suspends the damage.
    pub(super) fn lifelink_gains(
        &self,
        events: &[super::proposed_event::PendingEvent],
    ) -> Vec<LifelinkGain> {
        let mut totals: Vec<LifelinkGain> = Vec::new();
        for event in events {
            let ProposedEvent::Damage {
                source: Some(source),
                amount,
                ..
            } = event.event
            else {
                continue;
            };
            if amount <= 0 || !self.source_keywords(source).has(Keyword::Lifelink) {
                continue;
            }
            let Some(controller) = self.source_controller(source) else {
                continue;
            };
            if let Some(total) = totals.iter_mut().find(|total| total.source == source) {
                total.amount = total.amount.saturating_add(amount);
            } else {
                totals.push(LifelinkGain {
                    source,
                    controller,
                    amount,
                });
            }
        }
        totals
    }

    /// CR 702.80a: the `-1/-1` counters a wither source's surviving damage to
    /// creatures puts on them. They are proposed after damage replacements
    /// settle, so prevention and doubling apply first and counter
    /// replacements apply to the counters.
    pub(super) fn wither_counter_proposals(
        &self,
        events: &[super::proposed_event::PendingEvent],
    ) -> Vec<ProposedEvent> {
        let mut proposals = Vec::new();
        for event in events {
            let ProposedEvent::Damage {
                source: Some(source),
                target: ProposedDamageTarget::Object(target),
                amount,
                combat,
            } = event.event
            else {
                continue;
            };
            if amount <= 0 || !self.source_keywords(source).has(Keyword::Wither) {
                continue;
            }
            let Ok(permanent_id) = self.lookup_current_permanent(target) else {
                continue;
            };
            if !self.layer_view(permanent_id).is_creature() {
                continue;
            }
            let cause = if combat {
                super::proposed_event::EventCause::TurnAction
            } else {
                super::proposed_event::EventCause::Effect
            };
            proposals.push(ProposedEvent::CounterChange {
                provenance: super::proposed_event::CounterProvenance::new(cause),
                target,
                kind: CounterKind::MinusOneMinusOne,
                delta: amount,
                by: self.source_controller(source),
            });
        }
        proposals
    }

    /// Excess after replacement, measured against each applicable type (CR 120.10).
    /// Deathtouch makes one remaining damage lethal (CR 120.4a).
    fn excess_for_damage(
        &self,
        permanent_id: PermanentId,
        view: &crate::flow::statics::Characteristics,
        amount: i32,
        deathtouch: bool,
    ) -> i32 {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return 0;
        };
        let mut excess = 0;
        if view.is_creature() {
            let remaining = (view.toughness - permanent.damage).max(0);
            let lethal = if deathtouch {
                remaining.min(1)
            } else {
                remaining
            };
            excess = excess.max(amount - lethal);
        }
        if view.types.is_planeswalker() {
            excess = excess.max(amount - permanent.counter_count(CounterKind::Loyalty));
        }
        if view.types.is_battle() {
            excess = excess.max(amount - permanent.counter_count(CounterKind::Defense));
        }
        excess
    }

    pub(crate) fn commit_damage(
        &mut self,
        source: Option<ObjectId>,
        target: ProposedDamageTarget,
        amount: i32,
        combat: bool,
    ) -> EventResult {
        let mut result = EventResult::default();
        if amount <= 0 {
            return result;
        }
        let keywords = source
            .map(|object| self.source_keywords(object))
            .unwrap_or_default();
        let source_has_deathtouch = keywords.has(Keyword::Deathtouch);
        let combat_source = combat
            .then(|| source.and_then(|object_ref| self.object_event_ref(object_ref)))
            .flatten();

        match target {
            ProposedDamageTarget::Player(player) => {
                // Damage is still dealt to a player whose life total can't
                // change; only the life loss doesn't happen (CR 119.7).
                self.player_damage_capture(source, player, amount);
                let locked = self.life_total_cant_change(player);
                let Some(life) = self.state.life_mut(player) else {
                    return result;
                };
                let old_life = *life;
                if !locked {
                    *life = life.saturating_sub(amount);
                }
                let new_life = *life;
                let history = self.state.turn_history_mut(player);
                if combat {
                    history.combat_damage_taken += amount as u32;
                } else {
                    history.noncombat_damage_taken += amount as u32;
                }
                if let Some(source) = source.filter(|_| combat) {
                    result.combat_hit = Some(CombatPlayerHit {
                        source,
                        recipient: player,
                        amount,
                    });
                    // Combat damage comes only from creatures on the
                    // battlefield (CR 510.1), so the source has a snapshot.
                    let snapshot = self.snapshot_current_permanent(source);
                    debug_assert!(
                        snapshot.is_some(),
                        "combat source {source:?} off battlefield"
                    );
                    if let Some(source) = snapshot {
                        self.state
                            .record_combat_hit_source(super::turn::CombatHitSource {
                                player,
                                source,
                            });
                    }
                }

                self.emit(GameEvent::DamageDealt {
                    source,
                    target: DamageTarget::Player(player),
                    amount: amount as u32,
                    combat,
                });
                if let Some(source) = combat_source {
                    self.emit_observation_event(GameEvent::CombatDamageDealt {
                        source,
                        target: EventSubject::Player(player),
                        amount: amount as u32,
                    });
                }
                if old_life != new_life {
                    self.emit(GameEvent::LifeChanged {
                        player,
                        old: old_life,
                        new: new_life,
                        gain_ordinal: 0,
                    });
                }
            }
            ProposedDamageTarget::Object(object_ref) => {
                let Ok(permanent_id) = self.lookup_current_permanent(object_ref) else {
                    return result;
                };
                // CR 120.3: a permanent with several of these types receives
                // every applicable result, but this remains one damage event.
                let view = self.layer_view(permanent_id);
                result.excess_damage = Some(self.excess_for_damage(
                    permanent_id,
                    &view,
                    amount,
                    source_has_deathtouch,
                ));
                let event_target = self.object_event_ref(object_ref);
                if let Some(source) = source {
                    self.state.damage_history_mut().record(source, object_ref);
                }
                if view.is_creature() && keywords.has(Keyword::Wither) {
                    self.state
                        .mark_wither_damage(permanent_id, source_has_deathtouch);
                } else if view.is_creature() {
                    self.state
                        .mark_damage(permanent_id, amount, source_has_deathtouch);
                } else {
                    self.state.mark_dealt_damage(permanent_id);
                }
                if view.types.is_planeswalker() {
                    self.change_counter_total(permanent_id, CounterKind::Loyalty, -amount);
                }
                if view.types.is_battle() {
                    self.change_counter_total(permanent_id, CounterKind::Defense, -amount);
                }
                self.emit(GameEvent::DamageDealt {
                    source,
                    target: DamageTarget::Permanent(permanent_id),
                    amount: amount as u32,
                    combat,
                });
                if let (Some(source), Some(target)) = (combat_source, event_target) {
                    self.emit_observation_event(GameEvent::CombatDamageDealt {
                        source,
                        target: EventSubject::Object(target),
                        amount: amount as u32,
                    });
                }
            }
        }

        if let Some(source) = source {
            if let Ok(permanent) = self.lookup_current_permanent(source) {
                self.state.record_damage_dealt(permanent);
            }
        }
        if let Some(source) = source.filter(|_| combat) {
            if let Ok(permanent) = self.lookup_current_permanent(source) {
                self.state.record_combat_damage_dealt(permanent);
            }
            result.combat_damage = Some((source, amount as u32));
        }
        result.committed = true;
        result
    }

    pub(crate) fn change_life(&mut self, player: PlayerId, delta: i32) -> bool {
        self.apply_immediate_event(ProposedEvent::LifeChange {
            player,
            delta,
            lifelink: None,
        })
    }

    pub(super) fn can_gain_life(&self, player: PlayerId) -> bool {
        !self.life_total_cant_change(player)
            && !self.player_has(player, &Modification::CantGainLife)
    }

    /// Apply the change and return the signed amount that actually occurred.
    pub(crate) fn commit_life_change(&mut self, player: PlayerId, delta: i32) -> i32 {
        let blocked = if delta > 0 {
            !self.can_gain_life(player)
        } else {
            self.life_total_cant_change(player)
        };
        if delta == 0 || blocked {
            return 0;
        }
        let Some(life) = self.state.life_mut(player) else {
            return 0;
        };
        let old_life = *life;
        *life = life.saturating_add(delta);
        let new_life = *life;
        if old_life == new_life {
            return 0;
        }
        self.emit(GameEvent::LifeChanged {
            player,
            old: old_life,
            new: new_life,
            gain_ordinal: 0,
        });
        new_life - old_life
    }
    pub(crate) fn clear_damage(&mut self) {
        let mut keepers = Vec::new();
        self.for_each_functioning_static(None, |source, ability| {
            if matches!(ability, StaticAbility::KeepMarkedDamage) {
                keepers.extend(source.permanent);
            }
        });
        for index in 0..self.state.permanents.len() {
            let permanent_id = PermanentId(index);
            if keepers.contains(&permanent_id) {
                continue;
            }
            self.state.clear_damage(permanent_id);
        }
    }

    /// Damage-source keywords include until-EOT grants while the source is
    /// on the battlefield (Enter the Avatar State's lifelink), and static
    /// grants to a resolving spell (Lo and Li's Lesson spells).
    fn source_keywords(&self, source: ObjectId) -> Keywords {
        if let Ok(permanent_id) = self.lookup_current_permanent(source) {
            return self.with_layer_view(permanent_id, |v| v.keywords);
        }
        if let Some(lki) = self.object_lki(source) {
            return lki.keywords;
        }
        if let Some(spell) = self.spell_on_stack(source) {
            return self.spell_keywords(source, spell.controller);
        }
        self.state.source_base(source).1.keywords
    }

    pub(crate) fn source_controller(&self, source: ObjectId) -> Option<PlayerId> {
        if let Ok(id) = self.lookup_current_permanent(source) {
            return Some(self.state.permanents[id].as_ref()?.controller);
        }
        if let Some(controller) = self
            .spell_on_stack(source)
            .map(|spell| spell.controller)
            .or_else(|| {
                self.state
                    .spell_lki
                    .get(&source)
                    .map(|spell| spell.controller)
            })
        {
            return Some(controller);
        }
        self.object_lki(source)
            .map(|lki| lki.controller)
            .or_else(|| {
                self.state
                    .objects
                    .provenance(source)
                    .map(|(_, owner, _)| owner)
            })
    }

    /// A damage source matches as it is or last existed, including the
    /// controller and face of the spell that actually dealt the damage.
    pub(super) fn damage_source_in_scope(
        &self,
        whose: Whose,
        predicate: Option<&CardPredicate>,
        you: PlayerId,
        asker_source: ObjectId,
        damage_source: Option<ObjectId>,
    ) -> bool {
        if whose.is_any() && predicate.is_none() {
            return true;
        }
        let Some(damage_source) = damage_source else {
            return false;
        };
        self.source_controller(damage_source)
            .is_some_and(|controller| {
                whose.matches(you, controller, || {
                    self.object_lki(damage_source)
                        .map(|lki| lki.owner)
                        .or_else(|| {
                            self.state
                                .objects
                                .provenance(damage_source)
                                .map(|(_, owner, _)| owner)
                        })
                })
            })
            && predicate.is_none_or(|predicate| {
                self.spell_matches_predicate(damage_source, predicate, Asker::Source(asker_source))
            })
    }

    #[cfg(test)]
    pub(crate) fn gain_life(&mut self, player: PlayerId, amount: i32) {
        if amount > 0 {
            self.change_life(player, amount);
        }
    }

    /// The cleanup step (CR 514.2): "until end of turn" effects end and
    /// "once each turn" limits and "dealt damage this turn" reset.
    pub(crate) fn end_turn_modifiers(&mut self) {
        self.end_turn_effects();
        // "Until end of turn" control reverting is seen by this turn's delayed
        // watchers before they expire (CR 514.2, 603.7).
        self.process_game_events();
        self.expire_turn_cast_grants();
        self.end_skipped_combat_phases(self.active_player());
        if self
            .state
            .delayed_triggers
            .iter()
            .any(|trigger| trigger.expiry == DelayedExpiry::ThisTurn)
        {
            self.state
                .delayed_triggers_mut()
                .retain(|trigger| trigger.expiry != DelayedExpiry::ThisTurn);
        }
        for index in 0..self.state.permanents.len() {
            let permanent_id = PermanentId(index);
            if self.state.permanents[permanent_id]
                .as_ref()
                .is_some_and(|permanent| {
                    permanent.loyalty_activated_this_turn
                        || !permanent.activated_this_turn.is_empty()
                        || permanent.damage_history.any_this_turn()
                })
            {
                self.state.clear_permanent_turn_history(permanent_id);
            }
        }
    }
}
