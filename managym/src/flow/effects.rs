// effects.rs
// The one authority for continuous-effect records (`state::effect`): creating
// them as spells and abilities resolve, reading the rules effects they carry,
// and ending them at each duration boundary.
//
// Characteristic effects (types, keywords and firebending, ability loss, P/T)
// are applied with static abilities by layer and timestamp in
// `Game::characteristics` (`flow/statics.rs`); the rules queries here
// (blockability, death replacement, kept mana, hand size) read the same
// records.
//
// Expiry boundaries:
//   - cleanup ends `EndOfTurn` records (CR 514.2);
//   - an affected object changing zones ends its records (CR 400.7);
//   - a player's turn beginning ends the "until your next turn" records they
//     control, then their untap step phases their permanents in (CR 702.26a).

use crate::{
    experience::PresentationRule,
    flow::{game::Game, resolution::TargetingSource},
    state::{
        ability::DamageKind,
        card::{
            BlockRestriction, CardDefId, GraveyardMover, Keyword, Keywords, ReplacementEffect,
            ReplacementZone, Restriction, Skipped, StaticAbility,
        },
        effect::{Affected, ContinuousEffect, EffectDuration, MaxHandSize, Modification},
        game_object::{ObjectId, PermanentId, PlayerId, Timestamp},
        mana::Color,
        permanent::Permanent,
    },
};

/// Whether `record`, held by `you`, is a skip of `what` that names `player`.
fn is_skip(record: &ContinuousEffect, you: PlayerId, player: PlayerId, what: Skipped) -> bool {
    matches!(&record.modification, Modification::Replacement(effect)
        if effect.skips(you, player, what))
}

/// [`is_skip`] over whichever players hold `record`.
fn held_skip(record: &ContinuousEffect, player: PlayerId, what: Skipped) -> bool {
    (0..2)
        .map(PlayerId)
        .any(|you| record.affects_player(you) && is_skip(record, you, player, what))
}

impl Game {
    /// Record a continuous effect with a new timestamp. Every object in a set
    /// fixed at resolution (CR 611.2c) shares that timestamp.
    pub fn apply_continuous(
        &mut self,
        source: Option<ObjectId>,
        controller: PlayerId,
        affected: impl IntoIterator<Item = Affected>,
        modification: Modification,
        duration: EffectDuration,
    ) {
        self.record_continuous(source, None, controller, affected, modification, duration);
    }

    /// [`Game::apply_continuous`], naming the exact source object a
    /// source-bound duration follows.
    pub(crate) fn record_continuous(
        &mut self,
        source: Option<ObjectId>,
        source_object: Option<ObjectId>,
        controller: PlayerId,
        affected: impl IntoIterator<Item = Affected>,
        modification: Modification,
        duration: EffectDuration,
    ) {
        // CR 611.2b: the effect cannot start if its duration has already ended.
        let present_permanent = |object| {
            self.lookup_current_permanent(object)
                .ok()
                .filter(|&id| !self.is_phased_out(id))
                .map(|id| self.live_permanent(id))
        };
        let effect_source = source_object.or(source);
        let source_object = match duration {
            EffectDuration::WhileYouControlSource
            | EffectDuration::WhileSourceOnBattlefield
            | EffectDuration::WhileSourceTapped => {
                let Some(permanent) = source_object.and_then(present_permanent) else {
                    return;
                };
                if duration == EffectDuration::WhileYouControlSource
                    && permanent.controller != controller
                {
                    return;
                }
                if duration == EffectDuration::WhileSourceTapped && !permanent.tapped {
                    return;
                }
                source_object
            }
            EffectDuration::UntilSourceCastFromExile => source_object,
            _ => None,
        };
        let affected: Vec<Affected> = match duration {
            // CR 611.2b: an effect bound to a counter never starts on an
            // object that has none.
            EffectDuration::WhileAffectedHasCounter(kind) => affected
                .into_iter()
                .filter(|affected| match *affected {
                    Affected::Object(object) => present_permanent(object)
                        .is_some_and(|permanent| permanent.counter_count(kind) > 0),
                    _ => false,
                })
                .collect(),
            _ => affected.into_iter().collect(),
        };
        let changes_control = modification == Modification::Control;
        let source = source.and_then(|object| self.observed_source_definition(object));
        let timestamp = self.state.id_gen_mut().next_timestamp();
        let pt_delta = self
            .presentation
            .is_some()
            .then_some(&modification)
            .and_then(|m| match *m {
                Modification::ModifyPt { power, toughness } if power != 0 || toughness != 0 => {
                    Some((power, toughness))
                }
                _ => None,
            });
        let mut pt_objects = Vec::new();
        let keeps_player_source = matches!(
            modification,
            Modification::Replacement(_) | Modification::GrantStatic(_)
        );
        self.push_effects(affected.into_iter().map(|affected| {
            if let Affected::Object(object) = affected {
                if pt_delta.is_some() {
                    pt_objects.push(object);
                }
            }
            ContinuousEffect {
                timestamp,
                source,
                controller,
                affected,
                modification: modification.clone(),
                duration,
                source_object: if matches!(affected, Affected::Player(_)) && keeps_player_source {
                    effect_source
                } else {
                    source_object
                },
            }
        }));
        if let Some((power, toughness)) = pt_delta {
            self.presentation_pt_changed(&pt_objects, power, toughness);
        }
        if changes_control {
            self.refresh_control_with(Some(false), None);
        }
    }

    /// One indefinite record of `modification` on this stack or exile
    /// appearance, owned by `controller`.
    pub(super) fn push_object_effect(
        &mut self,
        object: ObjectId,
        controller: PlayerId,
        modification: Modification,
    ) {
        let timestamp = self.state.id_gen_mut().next_timestamp();
        self.push_effects([ContinuousEffect {
            timestamp,
            source: None,
            controller,
            affected: Affected::Object(object),
            modification,
            duration: EffectDuration::Indefinite,
            source_object: None,
        }]);
    }

    /// Earthbend's animation (CR 701.66a): the object becomes a 0/0 creature
    /// with haste in addition to its other types, as three records of one
    /// timestamp (layers 4, 7b and 6) that last as long as the object does.
    pub fn animate_permanent(
        &mut self,
        permanent_id: PermanentId,
        source: Option<ObjectId>,
        controller: PlayerId,
    ) {
        let Some(object) = self.permanent_object(permanent_id) else {
            return;
        };
        let timestamp = self.state.id_gen_mut().next_timestamp();
        let source = source.and_then(|object| self.observed_source_definition(object));
        let modifications = [
            Modification::BecomeCreature,
            Modification::SetBasePt {
                power: Some(0),
                toughness: Some(0),
            },
            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
        ];
        self.push_effects(modifications.map(|modification| ContinuousEffect {
            timestamp,
            source,
            controller,
            affected: Affected::Object(object),
            modification,
            duration: EffectDuration::Indefinite,
            source_object: None,
        }));
    }

    /// CR 701.43a: the exerted permanent won't untap during `player`'s next
    /// untap step. Each exert is its own record; all end at that step
    /// (CR 701.43b).
    pub(super) fn exert_permanent(&mut self, object: ObjectId, player: PlayerId) {
        let timestamp = self.state.id_gen_mut().next_timestamp();
        let source = self.observed_source_definition(object);
        self.push_effects([ContinuousEffect {
            timestamp,
            source,
            controller: player,
            affected: Affected::Object(object),
            modification: Modification::Restriction(Restriction::DoesntUntap),
            duration: EffectDuration::YourNextUntapStep,
            source_object: None,
        }]);
    }

    pub(super) fn push_effects(&mut self, records: impl IntoIterator<Item = ContinuousEffect>) {
        let mut records = records.into_iter().peekable();
        // Test emptiness before borrowing tracked state mutably: an empty
        // batch must preserve the derived caches.
        if records.peek().is_none() {
            return;
        }
        self.state.effects.extend(records);
        self.remove_invalid_defenders();
    }

    /// The `Affected` of a battlefield permanent's current incarnation.
    pub fn affected_permanent(&self, permanent_id: PermanentId) -> Option<Affected> {
        self.permanent_object(permanent_id).map(Affected::Object)
    }

    /// Records affecting the permanent's current incarnation, in timestamp
    /// order.
    pub fn effects_on(&self, permanent_id: PermanentId) -> impl Iterator<Item = &ContinuousEffect> {
        self.permanent_object(permanent_id)
            .into_iter()
            .flat_map(|object| self.state.effects.on(object))
    }

    /// The definition whose activated and triggered abilities the permanent
    /// has from its latest `HasAbilitiesOfSource` record (Koh). Callers that
    /// offer or fire those abilities check ability loss themselves.
    pub(crate) fn inherited_definition_id(&self, permanent_id: PermanentId) -> Option<CardDefId> {
        self.latest_inheritance(self.permanent_object(permanent_id)?)?
            .source
    }

    pub(super) fn latest_inheritance(&self, object: ObjectId) -> Option<&ContinuousEffect> {
        self.state
            .effects
            .on(object)
            .rfind(|record| record.modification == Modification::HasAbilitiesOfSource)
    }

    /// Records affecting a player, in timestamp order.
    pub fn player_effects(&self, player: PlayerId) -> impl Iterator<Item = &ContinuousEffect> {
        self.state.effects.on_player(player)
    }

    /// The controller whose next turn ends a timed hand-only casting restriction.
    pub(crate) fn hand_only_until(&self, player: PlayerId) -> Option<PlayerId> {
        self.player_effects(player)
            .find(|effect| {
                effect.modification == Modification::CastOnlyFromHand
                    && effect.duration == EffectDuration::UntilYourNextTurn
            })
            .map(|effect| effect.controller)
    }

    pub(super) fn permanent_has_modification(
        &self,
        permanent_id: PermanentId,
        wanted: &Modification,
    ) -> bool {
        self.effects_on(permanent_id)
            .any(|effect| effect.modification == *wanted)
    }

    /// "Can't be blocked this turn."
    pub fn cant_be_blocked(&self, permanent_id: PermanentId) -> bool {
        self.has_restriction(permanent_id, Restriction::CantBeBlocked)
    }

    /// Whether `restriction`, held by `holder`, keeps `blocker_id` from
    /// blocking `attacker_id` (CR 509.1b).
    pub(super) fn restriction_forbids_block(
        &self,
        restriction: &BlockRestriction,
        holder: PermanentId,
        attacker_id: PermanentId,
        blocker_id: PermanentId,
    ) -> bool {
        let (other, predicate) = match restriction {
            BlockRestriction::CantBlock(predicate) if holder == blocker_id => {
                (attacker_id, predicate)
            }
            BlockRestriction::CantBeBlockedBy(predicate) if holder == attacker_id => {
                (blocker_id, predicate)
            }
            BlockRestriction::CantBlock(_) | BlockRestriction::CantBeBlockedBy(_) => return false,
        };
        let source = self.live_permanent(holder).object;
        self.permanent_matches_predicate(other, predicate, super::statics::Asker::Source(source))
    }

    /// Whether a resolved effect on either creature keeps `blocker_id` from
    /// blocking `attacker_id` ("can't be blocked this turn except by creatures
    /// with haste").
    pub(super) fn effect_forbids_block(
        &self,
        attacker_id: PermanentId,
        blocker_id: PermanentId,
    ) -> bool {
        [attacker_id, blocker_id].into_iter().any(|holder| {
            self.effects_on(holder).any(|effect| {
                matches!(&effect.modification, Modification::BlockRestriction(restriction)
                    if self.restriction_forbids_block(restriction, holder, attacker_id, blocker_id))
            })
        })
    }

    /// "It doesn't untap during its controller's untap step."
    pub fn doesnt_untap(&self, permanent_id: PermanentId) -> bool {
        self.has_restriction(permanent_id, Restriction::DoesntUntap)
    }

    /// "It can't become untapped."
    pub fn cant_become_untapped(&self, permanent_id: PermanentId) -> bool {
        self.has_restriction(permanent_id, Restriction::CantBecomeUntapped)
    }

    /// CR 101.2, 122.6: whether counters can be put on this permanent.
    pub fn can_have_counters_put_on(&self, permanent_id: PermanentId) -> bool {
        !self.has_restriction(permanent_id, Restriction::CantHaveCountersPutOnIt)
    }

    /// CR 101.2, 701.21a: whether this permanent can be sacrificed, whether
    /// to pay a cost or because something says to.
    pub fn can_be_sacrificed(&self, permanent_id: PermanentId) -> bool {
        !self.has_restriction(permanent_id, Restriction::CantBeSacrificed)
    }

    /// "Its activated abilities can't be activated this turn", mana
    /// abilities and fixed mana taps included.
    pub fn activations_prohibited(&self, permanent_id: PermanentId) -> bool {
        self.has_restriction(permanent_id, Restriction::CantActivateAbilities)
    }

    pub(super) fn activations_prohibited_on(
        &self,
        board: &super::statics::LayerBoard,
        permanent_id: PermanentId,
    ) -> bool {
        self.has_restriction_on(board, permanent_id, Restriction::CantActivateAbilities)
    }

    /// "If it would die this turn, exile it instead."
    pub fn exiled_if_it_would_die(&self, permanent_id: PermanentId) -> bool {
        self.state.effects.has_replacement()
            && self.effects_on(permanent_id).any(|record| {
                matches!(&record.modification, Modification::Replacement(effect)
                if matches!(effect.as_ref(), ReplacementEffect::ExileInstead
                    | ReplacementEffect::GraveyardInstead {
                        what: GraveyardMover::This | GraveyardMover::ThisPermanent,
                        to: ReplacementZone::Exile,
                        counter: None,
                    }))
            })
    }

    /// Whether `player` keeps unspent mana of `color` as steps and phases end.
    pub fn keeps_unspent_mana(&self, player: PlayerId, color: Color) -> bool {
        self.player_has(player, &Modification::KeepUnspentMana(color))
    }

    /// Whether a resolved effect grants `player` an unlimited hand size.
    pub fn has_no_maximum_hand_size_effect(&self, player: PlayerId) -> bool {
        self.player_effects(player)
            .any(|effect| effect.modification == Modification::MaxHandSize(MaxHandSize::Unlimited))
    }

    /// `player`'s maximum hand size (CR 402.2): seven, changed by every
    /// effect that changes it in timestamp order (CR 613.11), never below
    /// zero, or `None` while the latest setting says they have none. A
    /// later "is N" replaces an earlier "no maximum", and a change applies
    /// only while there is a maximum to change.
    pub fn maximum_hand_size(&self, player: PlayerId) -> Option<usize> {
        let mut changes = Vec::new();
        self.for_each_functioning_static(None, |source, ability| {
            let StaticAbility::PlayerHas {
                who,
                modification,
                condition,
            } = ability
            else {
                return;
            };
            let Modification::MaxHandSize(change) = **modification else {
                return;
            };
            if !who.includes(source.controller, player)
                || condition.as_ref().is_some_and(|condition| {
                    !self.check_source_condition(condition, source.controller, source.object)
                })
            {
                return;
            }
            let timestamp = source
                .permanent
                .and_then(|id| self.state.permanents[id].as_ref())
                .map_or_else(
                    || Timestamp::entered_at(self.state[source.object].id),
                    |permanent| permanent.timestamp,
                );
            changes.push((timestamp, change));
        });
        changes.extend(self.player_effects(player).filter_map(|effect| {
            let Modification::MaxHandSize(change) = effect.modification else {
                return None;
            };
            Some((effect.timestamp, change))
        }));
        changes.sort_by_key(|&(timestamp, _)| timestamp);
        let maximum = changes
            .into_iter()
            .fold(Some(7_i64), |maximum, (_, change)| match change {
                MaxHandSize::Set(size) => Some(i64::from(size)),
                MaxHandSize::Adjust(delta) => maximum.map(|size| size + i64::from(delta)),
                MaxHandSize::Unlimited => None,
            });
        maximum.map(|size| size.max(0) as usize)
    }

    /// Whether damage can be prevented: no effect says it can't (CR 615.12).
    pub(crate) fn damage_can_be_prevented(&self, combat: bool) -> bool {
        // `player_has` reads printed statics as well as resolved effects.
        !(0..2).any(|seat| {
            [DamageKind::Any, DamageKind::Combat, DamageKind::Noncombat]
                .into_iter()
                .filter(|kind| kind.includes(combat))
                .any(|kind| {
                    self.player_has(PlayerId(seat), &Modification::DamageCantBePrevented(kind))
                })
        })
    }

    /// Whether spells and abilities can be countered: no effect says they
    /// can't (CR 101.2).
    pub(crate) fn counters_can_happen(&self) -> bool {
        !(0..2).any(|seat| self.player_has(PlayerId(seat), &Modification::NothingCanBeCountered))
    }

    /// Whether `player` may play their next creature card with flash timing.
    pub(crate) fn has_next_creature_cast_flash(&self, player: PlayerId) -> bool {
        self.player_effects(player)
            .any(|effect| effect.modification == Modification::NextCreatureCastFlash)
    }

    /// A creature spell cast or creature land played ends every next-creature
    /// flash grant for that player (CR 601.2i, 305.1).
    pub(crate) fn end_next_creature_cast_flash(&mut self, player: PlayerId) {
        self.end_effects(|effect| {
            effect.affects_player(player)
                && effect.modification == Modification::NextCreatureCastFlash
        });
    }

    /// Whether a record on a player makes `player` skip `what`; the record's
    /// player is the "you" of its `who`.
    pub(super) fn record_skips(&self, player: PlayerId, what: Skipped) -> bool {
        (0..2).map(PlayerId).any(|you| {
            self.player_effects(you)
                .any(|record| is_skip(record, you, player, what))
        })
    }

    /// How many of `player`'s next turns records skip (CR 614.10a).
    pub(super) fn turn_skip_records(&self, player: PlayerId) -> u32 {
        (0..2)
            .map(PlayerId)
            .map(|you| {
                self.player_effects(you)
                    .filter(|record| is_skip(record, you, player, Skipped::Turn))
                    .count() as u32
            })
            .sum()
    }

    /// End one record for each turn `player` skipped, oldest first.
    pub(super) fn spend_turn_skips(&mut self, player: PlayerId, mut spent: u32) {
        if spent == 0 {
            return;
        }
        self.state.effects.retain(|record| {
            let spends = spent > 0 && held_skip(record, player, Skipped::Turn);
            spent -= u32::from(spends);
            !spends
        });
    }

    /// The turn `player` skipped combat in is over, so its records end.
    pub(crate) fn end_skipped_combat_phases(&mut self, player: PlayerId) {
        self.end_effects(|record| held_skip(record, player, Skipped::CombatPhases));
    }

    /// Whether `player`'s life total can't change (CR 119.7).
    pub fn life_total_cant_change(&self, player: PlayerId) -> bool {
        self.player_effects(player)
            .any(|effect| effect.modification == Modification::LifeTotalCantChange)
    }

    /// Whether `player` has protection from `source` (CR 702.16b, 702.16j-k).
    pub(crate) fn player_protected_from(&self, player: PlayerId, source: &TargetingSource) -> bool {
        let protects = |modification: &Modification| match modification {
            Modification::GrantStatic(ability) => source.is_warded_off_by(ability, player),
            _ => false,
        };
        self.player_effects(player)
            .any(|effect| protects(&effect.modification))
            || self.layer_board().player_modifications[player.0]
                .iter()
                .any(|rule| protects(&rule.modification) && rule.applies(self))
    }

    /// The protection functioning statics give `player` now, as the effects
    /// an observation lists beside the records on that player. A static's
    /// effect has no duration of its own (CR 611.3a), so each is `Indefinite`
    /// with its source's timestamp (CR 613.7a).
    ///
    /// Only protection projects. Other player rules are observed as flags or
    /// not at all, and listing them would add shared-effect policy inputs for
    /// cards in current training decks.
    pub(crate) fn static_player_protections(&self, player: PlayerId) -> Vec<ContinuousEffect> {
        let is_protection = |modification: &Modification| {
            matches!(modification, Modification::GrantStatic(ability)
                if matches!(**ability, StaticAbility::Protection(_)))
        };
        // A condition can read the board again while counting other permanents.
        let board = self.layer_board();
        board.player_modifications[player.0]
            .iter()
            .filter(|rule| is_protection(&rule.modification) && rule.applies(self))
            .map(|rule| ContinuousEffect {
                timestamp: match self.lookup_current_permanent(rule.source) {
                    Ok(id) => self.live_permanent(id).timestamp,
                    Err(_) => Timestamp::entered_at(self.state[rule.source].id),
                },
                source: self.observed_source_definition(rule.source),
                controller: rule.controller,
                affected: Affected::Player(player),
                modification: rule.modification.clone(),
                duration: EffectDuration::Indefinite,
                source_object: Some(rule.source),
            })
            .collect()
    }

    /// Whether a granted "hexproof from [quality]" shields `player` from
    /// this source (CR 702.11d). The caller asks only for opponents' sources.
    pub(super) fn player_hexproof_from(&self, player: PlayerId, source: &TargetingSource) -> bool {
        self.player_effects(player).any(|effect| {
            matches!(&effect.modification, Modification::GrantStatic(ability)
                if matches!(**ability, StaticAbility::HexproofFrom(quality)
                    if source.matches(quality)))
        })
    }

    pub fn player_has(&self, player: PlayerId, modification: &Modification) -> bool {
        self.player_effects(player)
            .any(|effect| &effect.modification == modification)
            || self.static_player_rules(player, modification) > 0
    }

    /// How many functioning statics give `player` this rule now: each
    /// unconditional one, and each conditional one whose source's condition
    /// holds for its controller.
    pub(super) fn static_player_rules(
        &self,
        player: PlayerId,
        modification: &Modification,
    ) -> usize {
        if self.with_layer_board(|board| board.player_modifications[player.0].is_empty()) {
            return 0;
        }
        // A condition can read the board again while counting other permanents.
        let board = self.layer_board();
        board.player_modifications[player.0]
            .iter()
            .filter(|rule| &rule.modification == modification && rule.applies(self))
            .count()
    }

    pub(super) fn life_budget(&self, player: PlayerId) -> super::mana::CostBudget {
        super::mana::CostBudget {
            life: self.state.players[player.0].life,
            cant_change: self.life_total_cant_change(player),
            graveyard: self
                .state
                .zone_cards(crate::state::zone::ZoneType::Graveyard, player)
                .count() as u32,
        }
    }

    /// CR 119.4: paying zero is always legal. Positive payments require life
    /// that can change (CR 119.8), at least equal to the amount.
    pub(crate) fn can_pay_life(&self, player: PlayerId, life: u32) -> bool {
        life == 0 || self.life_budget(player).can_pay(life)
    }

    /// Whether the permanent is phased out (CR 702.26b): the one authority
    /// battlefield readers consult. `iter_battlefield_permanents`, the layer
    /// board's sources, the trigger index, targeting and combat skip it; the
    /// observation keeps its row with `phased_out: true`.
    #[inline]
    pub fn is_phased_out(&self, permanent_id: PermanentId) -> bool {
        self.state.any_phased_out()
            && self.state.permanents[permanent_id]
                .as_ref()
                .is_some_and(Permanent::is_phased_out)
    }

    /// Phases `permanents` out until their controllers' next untap steps
    /// (CR 702.26a), taking attached permanents along (CR 702.26g).
    pub fn phase_out(&mut self, permanents: impl IntoIterator<Item = PermanentId>) {
        let set = self.phase_out_set(permanents.into_iter().collect());
        if set.is_empty() {
            return;
        }
        for &id in &set {
            self.state.set_phased_out(id, true);
        }
        self.remove_invalid_defenders();
        let objects: Vec<ObjectId> = set
            .iter()
            .filter_map(|&id| self.permanent_object(id))
            .collect();
        // CR 702.26f: a "for as long as" duration can't see a phased-out
        // object. The duration ends rather than resuming at phase-in.
        self.end_effects(|effect| match effect.duration {
            EffectDuration::WhileYouControlSource
            | EffectDuration::WhileSourceOnBattlefield
            | EffectDuration::WhileSourceTapped => {
                effect.source_object.is_some_and(|id| objects.contains(&id))
            }
            EffectDuration::WhileAffectedHasCounter(_) => {
                matches!(effect.affected, Affected::Object(id) if objects.contains(&id))
            }
            _ => false,
        });
        // CR 506.4, 702.26b: a phased-out permanent leaves combat.
        for (&id, &object) in set.iter().zip(&objects) {
            self.remove_permanent_from_combat(id);
            if self.is_prepared(object) {
                self.remove_prepared_copy(object);
            }
        }
        self.refresh_control();
    }

    /// The permanents a phase-out of `permanents` covers: each live,
    /// phased-in one and, phasing out indirectly, everything attached to one
    /// (CR 702.26g).
    pub(crate) fn phase_out_set(&self, permanents: Vec<PermanentId>) -> Vec<PermanentId> {
        let mut set: Vec<PermanentId> = Vec::new();
        for id in permanents {
            if self.state.permanents[id]
                .as_ref()
                .is_some_and(|p| !p.phased_out)
                && !set.contains(&id)
            {
                set.push(id);
            }
        }
        let mut index = 0;
        while index < set.len() {
            let host = self.state.permanents[set[index]].as_ref().map(|p| p.object);
            if let Some(host) = host {
                for (slot, permanent) in self.state.permanents.iter().enumerate() {
                    let Some(permanent) = permanent else { continue };
                    if permanent.attached_object() == Some(host)
                        && !permanent.phased_out
                        && !set.contains(&PermanentId(slot))
                    {
                        set.push(PermanentId(slot));
                    }
                }
            }
            index += 1;
        }
        set
    }

    /// CR 702.26, 101.2: a phased-in permanent says permanents can't phase in.
    /// Only asked while something is phased out.
    fn phasing_in_is_prevented(&self) -> bool {
        if !self.may_have_restriction(Restriction::CantPhaseIn) {
            return false;
        }
        self.state
            .permanents
            .iter()
            .enumerate()
            .any(|(slot, permanent)| {
                permanent
                    .as_ref()
                    .is_some_and(|permanent| !permanent.phased_out)
                    && self.has_restriction(PermanentId(slot), Restriction::CantPhaseIn)
            })
    }

    /// CR 702.26a: as `player`'s untap step begins, the permanents they
    /// control that phased out directly phase in, and with each one
    /// whatever phased out attached to it. Phasing in is no zone change: no
    /// trigger sees it, and counters and attachments stay (CR 702.26d).
    pub(crate) fn phase_in(&mut self, player: PlayerId) {
        if !self.state.any_phased_out() || self.phasing_in_is_prevented() {
            return;
        }
        let phased: Vec<(PermanentId, ObjectId, PlayerId, Option<ObjectId>)> = self
            .state
            .permanents
            .iter()
            .enumerate()
            .filter_map(|(slot, permanent)| {
                let permanent = permanent.as_ref().filter(|p| p.phased_out)?;
                Some((
                    PermanentId(slot),
                    permanent.object,
                    permanent.controller,
                    permanent.attached_object(),
                ))
            })
            .collect();
        let is_phased = |object: ObjectId| phased.iter().any(|(_, other, ..)| *other == object);
        let mut phasing_in: Vec<(PermanentId, ObjectId)> = Vec::new();
        for &(id, object, controller, attached) in &phased {
            if controller == player
                && !attached.is_some_and(is_phased)
                && !phasing_in.iter().any(|(other, _)| *other == id)
            {
                phasing_in.push((id, object));
            }
        }
        let mut index = 0;
        while index < phasing_in.len() {
            let host = phasing_in[index].1;
            for &(id, object, _, attached) in &phased {
                if attached == Some(host) && !phasing_in.iter().any(|(other, _)| *other == id) {
                    phasing_in.push((id, object));
                }
            }
            index += 1;
        }
        if phasing_in.is_empty() {
            return;
        }
        for &(id, _) in &phasing_in {
            self.state.set_phased_out(id, false);
        }
        self.refresh_control();
        for (_, object) in phasing_in {
            if self.is_prepared(object) {
                self.create_prepared_copy(object);
            }
        }
    }

    /// `player`'s turn begins: their "until your next turn" records and
    /// delayed triggers end.
    pub(crate) fn end_until_your_next_turn_effects(&mut self, player: PlayerId) {
        self.end_effects(|effect| {
            effect.duration == EffectDuration::UntilYourNextTurn && effect.controller == player
        });
        if self.state.effects.has_end_of_your_next_turn(player) {
            self.state.effects.begin_end_of_your_next_turn(player);
        }
        if self.state.delayed_triggers.iter().any(|trigger| {
            trigger.expiry == crate::state::ability::DelayedExpiry::UntilYourNextTurn
                && trigger.controller == player
        }) {
            self.state.delayed_triggers_mut().retain(|trigger| {
                !(trigger.expiry == crate::state::ability::DelayedExpiry::UntilYourNextTurn
                    && trigger.controller == player)
            });
        }
    }

    /// `active`'s untap step has passed: records lasting through the next
    /// untap step of the controller of a permanent they affect end, whether
    /// or not that permanent would have untapped (CR 502.3).
    pub(crate) fn end_controllers_next_untap_step(&mut self, active: PlayerId) {
        self.end_effects(|effect| {
            effect.duration == EffectDuration::YourNextUntapStep && effect.controller == active
        });
        let controlled_by_active = |object: ObjectId| {
            self.state
                .permanent_of(object)
                .and_then(|id| self.state.permanents[id].as_ref())
                .is_some_and(|permanent| permanent.controller == active)
        };
        let ended: Vec<ObjectId> = self
            .state
            .effects
            .iter()
            .filter(|effect| effect.duration == EffectDuration::ControllersNextUntapStep)
            .filter_map(|effect| match effect.affected {
                Affected::Object(object) if controlled_by_active(object) => Some(object),
                _ => None,
            })
            .collect();
        if ended.is_empty() {
            return;
        }
        self.end_effects(|effect| {
            effect.duration == EffectDuration::ControllersNextUntapStep
                && matches!(effect.affected, Affected::Object(object) if ended.contains(&object))
        });
    }

    /// CR 514.2: "until end of turn" effects end in the cleanup step.
    pub(crate) fn end_turn_effects(&mut self) {
        if self.end_effects(|effect| {
            matches!(
                effect.duration,
                EffectDuration::EndOfTurn | EffectDuration::EndOfCombat
            )
        }) {
            self.refresh_control_with(Some(true), Some(PresentationRule::Cleanup));
        }
    }

    /// CR 511.3: "until end of combat" effects end as that step ends.
    pub(crate) fn end_combat_effects(&mut self) {
        if self.end_effects(|effect| effect.duration == EffectDuration::EndOfCombat) {
            self.refresh_control_with(Some(true), None);
        }
    }

    /// CR 400.7: the object that left is a new object; effects on it end,
    /// as do effects lasting while it remains on the battlefield or while
    /// their controller controls it.
    pub(crate) fn end_effects_on(&mut self, object: ObjectId) {
        self.end_effects(|effect| {
            effect.affects_object(object)
                || (matches!(
                    effect.duration,
                    EffectDuration::WhileYouControlSource
                        | EffectDuration::WhileSourceOnBattlefield
                        | EffectDuration::WhileSourceTapped
                ) && effect.source_object == Some(object))
        });
    }

    /// "For as long as you control [this]" ends when control of `object`
    /// passes to another player.
    pub(crate) fn end_effects_for_control_change(
        &mut self,
        object: ObjectId,
        controller: PlayerId,
    ) {
        self.end_effects(|effect| {
            effect.controller != controller
                && ((effect.duration == EffectDuration::WhileYouControlSource
                    && effect.source_object == Some(object))
                    || (effect.duration == EffectDuration::WhileYouControlAffected
                        && effect.affects_object(object)))
        });
    }

    pub(super) fn end_until_source_cast_from_exile(&mut self, source: ObjectId) {
        self.end_effects(|effect| {
            effect.duration == EffectDuration::UntilSourceCastFromExile
                && effect.source_object == Some(source)
        });
    }

    /// An indefinite copy supersedes older copy effects for this appearance.
    pub(super) fn supersede_copy_effects(&mut self, object: ObjectId) {
        if self.state.effects.copy_on(object).is_some() {
            self.end_effects(|effect| {
                effect.affects_object(object)
                    && matches!(effect.modification, Modification::Copy(_))
            });
        }
    }

    pub(super) fn end_effects(&mut self, ends: impl Fn(&ContinuousEffect) -> bool) -> bool {
        if !self.state.effects.iter().any(&ends) {
            return false;
        }
        self.state.effects.retain(|effect| !ends(effect));
        true
    }
}
