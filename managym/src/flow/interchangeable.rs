//! Equivalence classes of game-indistinguishable objects and action-space
//! folding.
//!
//! Two objects are interchangeable when they have identical object/permanent
//! state (modulo unique ids, settled `spell_entry` payment receipts, and plain
//! non-animating land summoning sickness / turn of entry), neither is face
//! down, neither has a layer-ordering timestamp (keyword counter, or a static
//! ability other than a grant of its own triggered ability), and neither is
//! referenced anywhere in live rules state outside its own zone slot, its own
//! permanent record, or the current decision's candidate list.
//!
//! Fail-closed by construction: the reference census and permanent comparator
//! destructure every live rules struct without `..`, so adding a new
//! id-bearing field fails to compile until it is explicitly classified.

use smallvec::{smallvec, SmallVec};
use std::{collections::BTreeMap, sync::Arc};

use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind},
    flow::{
        cast_permission::{CastPermissions, FaceDownExile, FaceDownViewer, PlayGrant, PlayRoute},
        combat::{AttackTarget, CombatState},
        decision::{
            AfterNaming, CastOffer, Decision, EffectFrame, FrameCompletion, Leftover,
            ManaProduction, OfferedCards, PendingManaBonus, ResolutionTarget, SpendCompletion,
            SuspendedResolution, TargetIteration,
        },
        event::{CombatPlayerHit, DamageTarget, GameEvent},
        game::{
            ActivatedTargeting, ActivationSource, CastChoices, DivisionParent, Game, GameProcedure,
            GameState, PendingChoice, SpellTargeting,
        },
        history_reads::HistoryReads,
        payment::{CostComponent, Help, Operation, Payment, PaymentProgress},
        priority::PriorityState,
        proposed_event::{
            DiscardCause, EntryFace, EntryQuestion, EventBatch, EventBinding, PendingEvent,
            ProposedDamageTarget, ProposedEvent, ReplacementId, ZoneEntry,
        },
        statics::{CharacteristicDetails, Characteristics},
        trigger::{
            DelayedTrigger, DelayedTriggerEvent, ExileLink, PendingTrigger, TriggerPlacement,
        },
        turn::{RecordedCast, TurnState},
    },
    state::{
        ability::{
            AbilitySet, AbilitySlot, ContextRead, Effect, EffectiveTrigger, GrantKey,
            LinkedAbilitySource,
        },
        binding::ObjectBinding,
        card::{AbilityGrant, CardType, SpellProfile, StaticAbility, StaticScope},
        effect::{Affected, ContinuousEffect, Modification},
        game_object::{
            AttachmentTarget, CardId, ObjectId, PermanentId, PermanentLki, PlayerId, Target,
            Timestamp,
        },
        permanent::{Permanent, PermanentHistory, SpellEntry, ValueChoice},
        player::Player,
        stack_object::{
            ActivatedAbilityOnStack, Departed, SpellOnStack, StackObject, TriggeredAbilityOnStack,
        },
        zone::ZoneType,
    },
};

/// Folded members of surviving actions: `(surviving_action_index, folded_object)`
/// pairs, stored inside `Game::published_decision` and absent when nothing
/// folded.
pub(crate) type ActionAliases = Option<Box<[(usize, ObjectId)]>>;

/// Flat, stack-first reference census over a small watched set of candidate
/// objects. Walks all live rules state once and marks any watched object named
/// anywhere in it.
struct ReferenceCensus<'a> {
    game: &'a Game,
    watch: &'a [ObjectId],
    viewer: Option<PlayerId>,
    /// A missing storage-slot bit rules out every generation in that slot.
    /// Collisions are resolved against the full object identity.
    watched_slots: u64,
    /// Large watch lists index all occurrences, including duplicates.
    by_object: Vec<(ObjectId, usize)>,
    has_perm_watch: bool,
    named_mask: u64,
    overflow: Vec<bool>,
}

impl<'a> ReferenceCensus<'a> {
    fn run(game: &'a Game, watch: &'a [ObjectId]) -> Self {
        let has_perm_watch = watch
            .iter()
            .any(|&obj| game.state.zones.zone_of(obj) == Some(ZoneType::Battlefield));
        Self::run_with_perm_flag(game, watch, has_perm_watch, None)
    }

    fn run_with_perm_flag(
        game: &'a Game,
        watch: &'a [ObjectId],
        has_perm_watch: bool,
        viewer: Option<PlayerId>,
    ) -> Self {
        let watched_slots = watch.iter().fold(0, |bits, id| bits | Self::slot_bit(*id));
        let mut by_object = Vec::new();
        if watch.len() > FOLD_INLINE {
            by_object.extend(
                watch
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(slot, object)| (object, slot)),
            );
            by_object.sort_unstable();
        }
        let mut census = Self {
            game,
            watch,
            viewer,
            watched_slots,
            by_object,
            has_perm_watch,
            named_mask: 0,
            overflow: if watch.len() > 64 {
                vec![false; watch.len() - 64]
            } else {
                Vec::new()
            },
        };
        if !watch.is_empty() {
            census.walk_game(game);
        }
        census
    }

    #[inline]
    fn is_named(&self, index: usize) -> bool {
        if index < 64 {
            (self.named_mask & (1u64 << index)) != 0
        } else {
            self.overflow[index - 64]
        }
    }

    #[inline]
    fn all_named(&self) -> bool {
        let len = self.watch.len();
        if len <= 64 {
            let full = if len == 64 {
                u64::MAX
            } else {
                (1u64 << len) - 1
            };
            self.named_mask == full
        } else {
            self.named_mask == u64::MAX && self.overflow.iter().all(|&b| b)
        }
    }

    #[inline]
    fn slot_bit(object: ObjectId) -> u64 {
        1 << (object.slot() % u64::BITS as usize)
    }

    #[inline]
    fn mark_object(&mut self, object: ObjectId) {
        if self.watched_slots & Self::slot_bit(object) == 0 {
            return;
        }
        if self.by_object.is_empty() {
            for (i, &watched) in self.watch.iter().enumerate() {
                if watched == object {
                    self.named_mask |= 1u64 << i;
                }
            }
            return;
        }
        let start = self
            .by_object
            .partition_point(|&(watched, _)| watched < object);
        for &(watched, i) in &self.by_object[start..] {
            if watched != object {
                break;
            }
            if i < 64 {
                self.named_mask |= 1u64 << i;
            } else {
                self.overflow[i - 64] = true;
            }
        }
    }

    #[inline]
    fn mark_opt_object(&mut self, object: Option<ObjectId>) {
        if let Some(object) = object {
            self.mark_object(object);
        }
    }

    #[inline]
    fn mark_permanent(&mut self, id: PermanentId) {
        if !self.has_perm_watch {
            return;
        }
        if let Some(permanent) = self
            .game
            .state
            .permanents
            .get(id.0)
            .and_then(Option::as_ref)
        {
            self.mark_object(permanent.object);
        }
    }

    #[inline]
    fn mark_opt_permanent(&mut self, id: Option<PermanentId>) {
        if let Some(id) = id {
            self.mark_permanent(id);
        }
    }

    #[inline]
    fn mark_card(&mut self, card: CardId) {
        self.mark_object(self.game.state.object_of(card));
    }

    #[inline]
    fn mark_target(&mut self, target: Target) {
        match target {
            Target::Player(_) | Target::StackAbility(_) => {}
            Target::Permanent(id) => self.mark_permanent(id),
            Target::StackSpell(object)
            | Target::GraveyardCard(object)
            | Target::ExiledCard(object) => {
                self.mark_object(object);
            }
        }
    }

    #[inline]
    fn mark_opt_target(&mut self, target: Option<Target>) {
        if let Some(target) = target {
            self.mark_target(target);
        }
    }

    #[inline]
    fn mark_opt_grant_key(&mut self, key: Option<GrantKey>) {
        if let Some(grantor) = key.and_then(GrantKey::grantor) {
            self.mark_permanent(grantor);
        }
    }

    fn mark_ability_grant(&mut self, grant: Option<AbilityGrant>) {
        if let Some(grant) = grant {
            self.mark_opt_grant_key(Some(grant.key));
            if let Some(attachment) = grant.attachment {
                self.mark_object(attachment.grantor);
            }
        }
    }

    #[inline]
    fn mark_ability_set(&mut self, set: AbilitySet) {
        match set {
            AbilitySet::Printed(_) => {}
            AbilitySet::Acquired(key) => self.mark_opt_grant_key(Some(key)),
        }
    }

    #[inline]
    fn mark_linked_ability_source(&mut self, linked: LinkedAbilitySource) {
        let LinkedAbilitySource { creator, set } = linked;
        self.mark_object(creator);
        self.mark_ability_set(set);
    }

    #[inline]
    fn mark_attack_target(&mut self, target: AttackTarget) {
        match target {
            AttackTarget::Player(_) => {}
            AttackTarget::Permanent(object) => self.mark_object(object),
        }
    }

    #[inline]
    fn mark_opt_attack_target(&mut self, target: Option<AttackTarget>) {
        if let Some(target) = target {
            self.mark_attack_target(target);
        }
    }

    fn walk_game(&mut self, game: &Game) {
        if let Some(choice) = &game.pending_choice {
            self.walk_pending_choice(choice, game.state.suspended_decision.is_none());
        }
        self.walk_game_state(&game.state);
    }

    fn walk_game_state(&mut self, state: &GameState) {
        let GameState {
            procedure,
            disclosure: _, // decklist visibility enum, no ids
            cards: _,      // immutable physical card roster
            objects: _,    // object storage
            permanents,
            object_to_permanent: _, // storage index
            object_lki: _,          // vouched history (departed objects)
            spell_lki: _,           // mana origins are visited through the triggers that read them
            players,
            zones: _,              // zone storage
            library_order_pins: _, // vouched: private branch sampling only, rules never read it
            library_top_exposure,
            library_top_announcement: _, // pins timing, not targets or choices
            turn,
            priority,
            stack_objects,
            combat,
            events: _, // vouched history
            pending_events,
            observation_events: _, // vouched history/projection
            pending_triggers,
            trigger_placement,
            delayed_triggers,
            exile_links,
            object_counters,
            effects,
            cast_permissions,
            suspended_decision,
            cast_caller,
            trigger_enqueue_counter: _,
            rng: _,
            id_gen: _,
        } = state;

        if let Some(exposure) = library_top_exposure {
            for seat in exposure.iter() {
                self.mark_opt_object(seat.current);
                // A card the resolving instruction revealed is no longer
                // interchangeable with its unrevealed copies.
                for &object in &seat.instruction {
                    self.mark_object(object);
                }
            }
        }

        // Procedure holds no object ids (OpeningHands is counts/stage, Finished is outcome).
        match procedure {
            GameProcedure::OpeningHands(_)
            | GameProcedure::Playing
            | GameProcedure::Finished(_) => {}
        }

        // PriorityState holds no object ids.
        let PriorityState {
            holder: _,
            consecutive_passes: _,
            pass_count: _,
            sba_done: _,
            loop_watch: _,
            resolution_owed: _,
        } = priority;

        // Battlefield permanents: `attached_to` and chosen objects name other
        // battlefield permanents. A settled permanent's `spell_entry.payment` is vouched as
        // history.
        if self.has_perm_watch {
            for permanent in permanents.iter().flatten() {
                let Permanent {
                    chosen,
                    transforms: _,
                    entered_face_down: _,
                    id: _,
                    object: _, // own slot record
                    controller: _,
                    control_differs_from_entry: _,
                    tapped: _,
                    phased_out: _,
                    designations: _,
                    class_level: _,
                    chosen_modes: _,
                    chosen_modes_this_turn: _,
                    without_continuous_control: _,
                    damage: _,
                    deathtouch_damage: _,
                    history: _,
                    entry_turn: _,
                    counters: _,
                    keyword_counter_timestamps: _,
                    timestamp: _,
                    attacking: _,
                    spell_entry: _, // vouched as history for settled permanents
                    attached_to,
                    spent_abilities,
                    loyalty_activated_this_turn: _,
                } = permanent;
                self.mark_opt_object(attached_to.and_then(AttachmentTarget::object));
                for &(set, _) in spent_abilities.iter() {
                    self.mark_ability_set(set);
                }
                if let Some(ValueChoice::Objects(objects)) = chosen.as_deref() {
                    for &object in objects {
                        self.mark_object(object);
                    }
                }
            }
            if self.all_named() {
                return;
            }
        }

        for player in players {
            let Player {
                id: _,
                index: _,
                deck: _,          // immutable roster
                sideboard: _,     // immutable roster
                known_hand: _,    // definition counts only
                known_library: _, // definition counts by rank only
                name: _,
                life: _,
                starting_life: _,
                counters: _,
                drew_when_empty: _,
                enduring_story: _,
                speed: _,
                mana_pool,
            } = player;
            mana_pool.visit_referenced_objects(|obj| self.mark_object(obj));
        }

        self.walk_turn_state(turn);
        if self.all_named() {
            return;
        }

        for stack_object in stack_objects {
            self.walk_stack_object(stack_object);
        }

        if self.has_perm_watch {
            if let Some(combat) = combat.as_deref() {
                self.walk_combat_state(combat);
            }
        }
        if self.all_named() {
            return;
        }

        for event in pending_events {
            self.walk_game_event(event);
        }

        for trigger in pending_triggers {
            self.walk_pending_trigger(trigger);
        }

        if let Some(placement) = trigger_placement.as_deref() {
            let TriggerPlacement {
                remaining,
                active: _,
                group: _,
                placing,
            } = placement;
            for trigger in remaining {
                self.walk_pending_trigger(trigger);
            }
            if let Some(trigger) = placing {
                self.walk_pending_trigger(trigger);
            }
        }

        for delayed in delayed_triggers {
            self.walk_delayed_trigger(delayed);
        }

        for link in exile_links {
            let ExileLink {
                source,
                ability_set,
                exiled_object,
                return_to: _,
                turn: _,
            } = link;
            self.mark_object(*source);
            self.mark_ability_set(*ability_set);
            self.mark_object(*exiled_object);
        }

        for &object in object_counters.keys() {
            self.mark_object(object);
        }

        for effect in effects.iter() {
            let ContinuousEffect {
                timestamp: _,
                source: _,
                controller: _,
                affected,
                modification: _,
                duration: _,
                source_object,
            } = effect;
            match affected {
                Affected::Player(_) | Affected::NextSpell(_) => {}
                Affected::Object(object) => self.mark_object(*object),
            }
            self.mark_opt_object(*source_object);
        }

        self.walk_cast_permissions(cast_permissions);

        if let Some(suspended) = suspended_decision {
            self.walk_suspended(suspended, true);
        }

        if let Some(caller) = cast_caller.as_deref() {
            self.walk_suspended(caller, false);
        }
    }

    fn walk_turn_state(&mut self, turn: &TurnState) {
        let TurnState {
            player_controls: _,
            active_player: _,
            turn_number: _,
            turns_completed: _,
            phase_segments_completed: _,
            lands_played: _,
            casts,
            history: _,
            graveyard_arrivals: _, // gated in `same_object_pair_cheap`
            drawn_this_turn,
            entered_this_turn: _, // gated in `same_permanent_state_cheap`
            damage_pairs,
            combat_hit_sources,
            attacks_this_turn: _, // per-object count compared in `same_permanent_state_cheap`
            crewed_this_turn,
            counters_put_this_turn: _, // per-object entries compared in `post_census_permanents_equivalent` for readers
            ability_uses_this_turn,
            ability_resolutions_this_turn,
            extra_turns: _,
            extra_turns_begun: _,
            beginning: _,
            resume_with: _,
            additional_combats: _,
            additional_upkeep_steps: _,
            additional_end_steps: _,
            in_additional_upkeep: _,
            combat_attackers: _,
            combat_followed_by_main: _,
            extra_main_resume: _,
            day_night: _,
            current_phase: _,
            current_step: _,
            step_initialized: _,
            turn_based_actions_complete: _,
            cleanup_priority: _,
            active_drew_this_step: _,
        } = turn;

        // Last turn's rules read counts only, so its casts don't pin objects.
        for seat_casts in &casts.this_turn {
            for RecordedCast {
                object,
                profile: _,
                outside_hand: _,
                ordinal: _,
            } in seat_casts
            {
                self.mark_object(*object);
            }
        }
        let reads = self.game.history_reads();
        if !drawn_this_turn.is_empty() && self.game.drawn_this_turn_matters() {
            for &object in drawn_this_turn {
                // A revealed hand still keeps its draw history private.
                if self.viewer.is_none_or(|viewer| {
                    self.game.state.zones.zone_of(object) == Some(ZoneType::Hand)
                        && self
                            .game
                            .shares_information(viewer, self.game.state[object].owner)
                }) {
                    self.mark_object(object);
                }
            }
        }
        if reads.reads(HistoryReads::DAMAGE_PAIRS) {
            damage_pairs.visit_objects(|obj| self.mark_object(obj));
        }
        if reads.reads(HistoryReads::COMBAT_HITS) {
            for hit in combat_hit_sources {
                self.walk_object_lki(&hit.source);
            }
        }
        if reads.reads(HistoryReads::CREWED) {
            for &(crewer, vehicle) in crewed_this_turn {
                self.mark_object(crewer);
                self.mark_object(vehicle);
            }
        }
        // A permanent's own spent activations are state of that permanent:
        // `same_permanent_state_cheap` compares them, so twins that used the
        // same ability still fold.
        for &key in ability_uses_this_turn.keys() {
            if matches!(key.slot, AbilitySlot::Activated(_))
                && self.game.state.permanent_of(key.source).is_some()
            {
                self.mark_ability_set(key.set);
            } else {
                self.mark_ability_key(key);
            }
        }
        for &key in ability_resolutions_this_turn.keys() {
            self.mark_ability_key(key);
        }
    }

    fn mark_ability_key(&mut self, key: crate::state::ability::AbilityKey) {
        self.mark_object(key.source);
        self.mark_ability_set(key.set);
    }

    fn walk_combat_state(&mut self, combat: &CombatState) {
        let CombatState {
            first_strikers,
            regular_damage_step: _,
            attack_targets,
            attacked: _, // per-object membership compared in `same_permanent_state_cheap`
            attacker_removed: _,
            orphaned_blockers,
            attacker_to_blockers,
            already_attacking,
            blocked,
            attackers_to_declare: _, // vouched candidate list for DeclareAttackers
            blockers_to_declare: _,  // vouched candidate list for DeclareBlockers
            declined_attackers: _,   // vouched symmetry-breaking list for DeclareAttackers
            declined_blockers: _,    // vouched symmetry-breaking list for DeclareBlockers
            detached_declarers: _,   // already excluded from declaration candidates
            attack_tax_charged: _,   // the pending payment is the decision itself
        } = combat;
        for &id in first_strikers {
            self.mark_permanent(id);
        }
        // Attackers already in combat before declaration (CR 508.4) do not fire
        // `AttackersDeclared` triggers at the end of declaration; mark them so
        // they never fold with newly declared attackers. Unblocked attackers
        // with no blockers yet compare by combat role in `same_combat_role`.
        for &(id, _) in attack_targets.iter().take(*already_attacking) {
            self.mark_permanent(id);
        }
        // Any permanent currently being attacked (a planeswalker) is referenced
        // by combat state and must not fold with unattacked copies.
        for &(_, target) in attack_targets {
            self.mark_opt_attack_target(target);
        }
        for &id in blocked.iter().chain(orphaned_blockers) {
            self.mark_permanent(id);
        }
        for (&attacker, blockers) in attacker_to_blockers {
            if !blockers.is_empty() {
                self.mark_permanent(attacker);
                for &blocker in blockers {
                    self.mark_permanent(blocker);
                }
            }
        }
    }

    fn walk_cast_permissions(&mut self, perms: &CastPermissions) {
        let CastPermissions {
            grants,
            spent_types,
            face_down,
        } = perms;
        for FaceDownExile {
            object,
            viewer,
            condition: _,
        } in face_down
        {
            self.mark_object(*object);
            match viewer {
                Some(FaceDownViewer::Source { source, viewers: _ }) => self.mark_object(*source),
                Some(FaceDownViewer::Player(_)) | None => {}
            }
        }
        for grant in grants {
            let PlayGrant {
                key: _,
                origin: _,
                object,
                player: _,
                until: _,
                terms: _,
                source,
                granted_turn: _,
                fixed_cost: _,
                keyword: _,
                group: _,
            } = grant;
            self.mark_object(*object);
            self.mark_opt_object(*source);
        }
        for &(_, route) in spent_types {
            self.walk_play_route(route);
        }
    }

    fn walk_play_route(&mut self, route: PlayRoute) {
        if let PlayRoute::Static { source, .. } = route {
            self.mark_object(source);
        }
    }

    fn walk_cast_choices(&mut self, cast: &CastChoices) {
        let CastChoices {
            leave_stack: _,
            profile: _,
            route,
            limited_route: _,
            from_prepared: _,
            flash_surcharge: _,
            kicked: _,
            alternative: _,
            x: _,
            replicate: _,
            casualty: _,
            conspire: _,
            harmonize,
            additional_cost: _,
            priced_modes: _,
            hybrid: _,
            spending: _,
            resolving: _,
            origin: _,
            window_keyword: _,
        } = cast;
        if let Some(route) = route {
            self.walk_play_route(*route);
        }
        self.mark_opt_object(harmonize.creature());
    }

    fn walk_activation_source(&mut self, source: ActivationSource) {
        match source {
            ActivationSource::Permanent(id) => self.mark_permanent(id),
            ActivationSource::Card(card) => self.mark_card(card),
        }
    }

    fn walk_object_binding(&mut self, binding: &ObjectBinding) {
        let ObjectBinding {
            object,
            selection: _,
            known_to: _,
        } = binding;
        self.mark_object(*object);
    }

    fn walk_object_lki(&mut self, lki: &PermanentLki) {
        let PermanentLki {
            copiable: _,
            transforms: _,
            inherited_from: _,
            granted_abilities: _,
            keywords: _,
            creature_types: _,
            permanent,
            battlefield: _,
            attached_to,
            attachments,
            meld_partner,
            abilities_lost: _,
            dealt_damage_this_turn: _,
            power: _,
            toughness: _,
            counters: _,
            object,
            owner: _,
            controller: _,
            definition_id: _,
            presentation_id: _,
        } = lki;
        self.mark_permanent(*permanent);
        self.mark_opt_object(attached_to.and_then(AttachmentTarget::object));
        for attachment in attachments
            .iter()
            .flat_map(|attachments| attachments.iter())
        {
            self.mark_object(*attachment);
        }
        self.mark_opt_object(*meld_partner);
        self.mark_object(*object);
    }

    fn walk_spell_on_stack(&mut self, spell: &SpellOnStack) {
        let SpellOnStack {
            leave_stack: _,
            cast_from: _,
            from_prepared: _,
            profile: _,
            id: _,
            object,
            controller: _,
            source_definition_id: _,
            answers,
            kicked: _,
            x: _,
            replicate: _,
            storm: _,
            casualty,
            conspire: _,
            chosen_modes: _,
            spent,
            extra_entry_counters: _,
            sneak_defender,
        } = spell;
        self.mark_object(*object);
        if let Some(crate::flow::combat::AttackTarget::Permanent(defender)) = sneak_defender {
            self.mark_object(*defender);
        }
        for &target in &answers.chosen {
            self.mark_target(target);
        }
        spent.visit_referenced_objects(|obj| self.mark_object(obj));
        for &grantor in casualty {
            self.mark_object(grantor);
        }
    }

    fn walk_stack_object(&mut self, stack_object: &StackObject) {
        match stack_object {
            StackObject::Spell(spell) => self.walk_spell_on_stack(spell),
            StackObject::ActivatedAbility(ability) => {
                self.walk_activated_ability_on_stack(ability);
            }
            StackObject::TriggeredAbility(trigger) => self.walk_triggered_ability(trigger),
        }
    }

    // A resolving trigger remains stacked through its last instruction (CR 608.2).
    // Only a rule that inspects mana origins can distinguish those sources after
    // the spell leaves. Its copyable choices are visited separately.
    fn walk_trigger_mana_sources(
        &mut self,
        context: Option<Target>,
        reads_sources: impl FnOnce() -> bool,
    ) {
        let Some(Target::StackSpell(spell)) = context else {
            return;
        };
        let Some(spell) = self.game.state.spell_lki.get(&spell) else {
            return;
        };
        if reads_sources() {
            for origin in spell.spent.mana().iter().filter_map(|unit| unit.source) {
                self.mark_object(origin.object);
            }
        }
    }

    fn walk_triggered_ability(&mut self, trigger: &TriggeredAbilityOnStack) {
        let TriggeredAbilityOnStack {
            source_face: _,
            program: _,
            follows_departure: _,
            triggering_amount: _,
            remembered,
            source_transforms: _,
            id: _,
            controller: _,
            source_identity,
            source_lki,
            source_definition_id: _,
            ability_index: _,
            answers,
            context,
            departed,
            player: _,
            kicked: _,
            x: _,
            spent,
            chosen_modes: _,
            inline: _,
            inherited_from: _,
            acquired,
        } = trigger;
        for binding in remembered {
            self.walk_object_binding(binding);
        }
        if let Some(source) = source_identity {
            self.mark_object(source.object());
        }
        if let Some(lki) = source_lki {
            self.walk_object_lki(lki);
        }
        for &target in &answers.chosen {
            self.mark_target(target);
        }
        self.walk_trigger_mana_sources(*context, || {
            super::resolution::stacked_trigger_rule(trigger).reads_for_modes(
                ContextRead::TriggeringSpellManaSources,
                Some(&trigger.chosen_modes),
            )
        });
        self.mark_opt_target(*context);
        self.walk_departed(departed.as_deref());
        spent.visit_referenced_objects(|obj| self.mark_object(obj));
        self.mark_opt_grant_key(*acquired);
    }

    fn walk_activated_ability_on_stack(&mut self, ability: &ActivatedAbilityOnStack) {
        let ActivatedAbilityOnStack {
            effects: _,
            copiable_ability: _,
            program: _,
            cant_be_copied: _,
            source_transforms: _,
            inherited_from: _,
            id: _,
            controller: _,
            source_definition_id: _,
            source_object,
            ability_index: _,
            answers,
            attached,
            x: _,
            loyalty_change: _,
            linked_set,
            acquired,
            paid,
        } = ability;
        self.mark_object(*source_object);
        for &target in &answers.chosen {
            self.mark_target(target);
        }
        self.mark_opt_object(*attached);
        self.mark_ability_grant(*acquired);
        if let Some(set) = linked_set {
            self.mark_ability_set(*set);
        }
        paid.visit_referenced_objects(|obj| self.mark_object(obj));
    }

    fn walk_pending_trigger(&mut self, trigger: &PendingTrigger) {
        let PendingTrigger {
            program: _,
            follows_departure: _,
            triggering_amount: _,
            remembered,
            source_identity,
            targets,
            source_lki,
            ability_index: _,
            controller: _,
            id: _,
            ordering_class: _,
            context,
            departed,
            player: _,
            kicked: _,
            x: _,
            spent,
            attacker,
            chosen_modes: _,
            modes_chosen: _,
            inline: _,
            inherited_from: _,
            acquired,
        } = trigger;
        for binding in remembered {
            self.walk_object_binding(binding);
        }
        if let Some(source) = source_identity {
            self.mark_object(source.object());
        }
        for &target in &targets.answers.chosen {
            self.mark_target(target);
        }
        if let Some(lki) = source_lki {
            self.walk_object_lki(lki);
        }
        let game = self.game;
        self.walk_trigger_mana_sources(*context, || {
            game.pending_trigger_rule(trigger).is_none_or(|rule| {
                rule.reads_for_modes(
                    ContextRead::TriggeringSpellManaSources,
                    trigger.final_modes(),
                )
            })
        });
        self.mark_opt_target(*context);
        match departed.as_deref() {
            Some(Departed::Spell(copy)) => self.walk_spell_on_stack(&copy.spell),
            Some(Departed::Ability(ability)) => self.walk_stack_object(ability),
            None => {}
        }
        spent.visit_referenced_objects(|obj| self.mark_object(obj));
        self.mark_opt_permanent(*attacker);
        self.mark_opt_grant_key(*acquired);
    }

    fn walk_departed(&mut self, departed: Option<&Departed>) {
        match departed {
            Some(Departed::Spell(copy)) => self.walk_spell_on_stack(&copy.spell),
            Some(Departed::Ability(ability)) => self.walk_stack_object(ability),
            None => {}
        }
    }

    fn walk_delayed_trigger(&mut self, delayed: &DelayedTrigger) {
        let DelayedTrigger {
            remembered,
            departed,
            event,
            controller: _,
            source_identity,
            effects: _,
            frequency: _,
            expiry: _,
            x: _,
        } = delayed;
        for binding in remembered {
            self.walk_object_binding(binding);
        }
        self.walk_departed(departed.as_deref());
        match event {
            DelayedTriggerEvent::Leaves {
                watched,
                or_exiled: _,
                controller: _,
            } => self.mark_object(*watched),
            DelayedTriggerEvent::Whenever(_) | DelayedTriggerEvent::OnTurn { .. } => {}
        }
        self.mark_object(source_identity.object());
    }

    fn walk_game_event(&mut self, event: &GameEvent) {
        match event {
            GameEvent::PermanentSacrificed {
                object_id,
                controller: _,
                exploiter,
            } => {
                self.mark_object(*object_id);
                self.mark_opt_object(*exploiter);
            }
            GameEvent::PermanentChampioned {
                champion,
                championed,
                controller: _,
            } => {
                self.mark_object(*champion);
                self.mark_object(*championed);
            }
            GameEvent::CardRevealed { .. }
            | GameEvent::LifeChanged { .. }
            | GameEvent::PlayerCountersPut { .. }
            | GameEvent::CardDrawn { .. }
            | GameEvent::Bent { .. }
            | GameEvent::Scried { .. }
            | GameEvent::Proliferated { .. }
            | GameEvent::FacedDilemma { .. }
            | GameEvent::CoinFlipped { .. }
            | GameEvent::DieRolled { .. }
            | GameEvent::Surveilled { .. }
            | GameEvent::Connived { .. }
            | GameEvent::LibrarySearched { .. }
            | GameEvent::CardsLeftGraveyard { .. }
            | GameEvent::CardsExiled { .. }
            | GameEvent::TurnStarted { .. }
            | GameEvent::DayNightChanged { .. }
            | GameEvent::StepStarted { .. }
            | GameEvent::CombatAttackersDeclared { .. }
            | GameEvent::BlockersDeclared { .. }
            | GameEvent::CombatDamageDealt { .. }
            | GameEvent::PermanentsDied { .. } => {}
            GameEvent::CardsDiscarded { cards, .. } => {
                for &card in cards {
                    self.mark_object(card);
                }
            }
            GameEvent::CardCycled { object, .. } => self.mark_object(*object),
            GameEvent::CrewsOrSaddles {
                creature, target, ..
            } => {
                self.mark_permanent(*creature);
                self.mark_permanent(*target);
            }
            GameEvent::PermanentTransformed { permanent }
            | GameEvent::ControlChanged { permanent, .. } => self.mark_permanent(*permanent),
            GameEvent::BlocksAssigned(assignments) => {
                for assignment in assignments {
                    self.mark_permanent(assignment.attacker);
                    if let Some((blocker, _)) = assignment.blocker {
                        self.mark_permanent(blocker);
                    }
                }
            }
            GameEvent::CardMoved {
                object_id,
                departed,
                ..
            } => {
                self.mark_object(*object_id);
                self.mark_opt_object(*departed);
            }
            GameEvent::DamageDealt {
                source,
                target,
                amount: _,
                combat: _,
            } => {
                self.mark_opt_object(*source);
                match target {
                    DamageTarget::Player(_) => {}
                    DamageTarget::Permanent(id) => self.mark_permanent(*id),
                }
            }
            GameEvent::SpellCast {
                object_id,
                targets,
                caster: _,
                spend_before: _,
                spend_after: _,
            } => {
                self.mark_object(*object_id);
                for &target in targets {
                    self.mark_target(target);
                }
            }
            GameEvent::SpellResolved { object_id } => self.mark_object(*object_id),
            GameEvent::SpellCopied {
                object_id,
                controller: _,
            } => self.mark_object(*object_id),
            GameEvent::SpellCountered { object_id, by } => {
                self.mark_object(*object_id);
                self.mark_opt_object(*by);
            }
            GameEvent::AbilityCountered {
                ability: _,
                source_object,
                controller: _,
                by,
            } => {
                self.mark_opt_object(*source_object);
                self.mark_opt_object(*by);
            }
            GameEvent::AbilityTriggered {
                source_object,
                controller: _,
                ability: _,
                attacker,
            } => {
                self.mark_opt_object(*source_object);
                self.mark_opt_permanent(*attacker);
            }
            GameEvent::LoyaltyAbilityActivated {
                player: _,
                source_object,
                counters_removed: _,
            } => self.mark_object(*source_object),
            GameEvent::AbilityActivated {
                player: _,
                source_object,
                exhaust: _,
                stack_ability: _,
            } => self.mark_object(*source_object),
            GameEvent::DeathBatch { deaths } => {
                for death in deaths {
                    self.mark_object(death.arrival);
                    self.mark_object(death.departed);
                }
            }
            GameEvent::Simultaneous { events } => {
                for event in events {
                    self.walk_game_event(event);
                }
            }
            GameEvent::BatchBreak => {}
            GameEvent::PermanentTapped { permanent, .. }
            | GameEvent::PermanentUntapped { permanent }
            | GameEvent::CountersPut { permanent, .. }
            | GameEvent::ClassLevelGained { permanent, .. }
            | GameEvent::LastCounterRemoved { permanent, .. } => self.mark_permanent(*permanent),
            GameEvent::PermanentTargeted {
                permanent,
                by,
                by_controller: _,
            } => {
                self.mark_permanent(*permanent);
                self.mark_target(*by);
            }
            GameEvent::PlayerTargeted { by, .. } => self.mark_target(*by),
            GameEvent::SpellTargeted {
                spell,
                by,
                by_controller: _,
            } => {
                self.mark_target(Target::StackSpell(*spell));
                self.mark_target(*by);
            }
            GameEvent::AttackersDeclared {
                player: _,
                attackers,
                permanent_defenders,
                total_power: _,
                earlier_max_power: _,
            } => {
                for &id in attackers {
                    self.mark_permanent(id);
                }
                if let Some(defenders) = permanent_defenders.as_deref() {
                    for &(attacker, defender) in defenders {
                        self.mark_permanent(attacker);
                        self.mark_attack_target(defender);
                    }
                }
            }
            GameEvent::CombatDamageToPlayers { hits } => {
                for CombatPlayerHit {
                    source,
                    recipient: _,
                    amount: _,
                } in hits
                {
                    self.mark_object(*source);
                }
            }
            GameEvent::PermanentDealtDamage {
                object,
                amount: _,
                combat: _,
            } => self.mark_object(*object),
            GameEvent::ExiledCardPlayed { player: _, exiled } => self.mark_object(*exiled),
            GameEvent::LandPlayed { land, .. } => self.mark_object(*land),
            GameEvent::CombatDamageTotals { dealt } => {
                for &(object, _) in dealt {
                    self.mark_object(object);
                }
            }
        }
    }

    fn walk_activated_targeting(&mut self, targeting: &ActivatedTargeting) {
        let ActivatedTargeting {
            player: _,
            source,
            ability_index: _,
            ability,
            copiable_ability: _,
            targets,
            x: _,
            spent,
        } = targeting;
        self.walk_activation_source(*source);
        for object in spent.paid_as(crate::state::payment::How::Unattached) {
            self.mark_object(object);
        }
        self.mark_ability_grant(ability.acquired);
        for &target in &targets.answers.chosen {
            self.mark_target(target);
        }
    }

    fn walk_spell_targeting(&mut self, targeting: &SpellTargeting) {
        let SpellTargeting {
            player: _,
            object,
            cast,
            chosen_modes: _,
            targets,
        } = targeting;
        self.mark_object(*object);
        self.walk_cast_choices(cast);
        for &target in &targets.answers.chosen {
            self.mark_target(target);
        }
    }

    fn walk_pending_choice(&mut self, choice: &PendingChoice, is_current: bool) {
        match choice {
            PendingChoice::Pay { player: _, payment } => self.walk_payment(payment, is_current),
            PendingChoice::ActivatedTarget(targeting) => self.walk_activated_targeting(targeting),
            PendingChoice::AnnounceX {
                player: _,
                object,
                cast,
            }
            | PendingChoice::AnnounceHybrid {
                player: _,
                object,
                cast,
            }
            | PendingChoice::AdditionalCost {
                object,
                player: _,
                cast,
            }
            | PendingChoice::HarmonizeTap {
                object,
                player: _,
                cast,
            }
            | PendingChoice::FreeCastChoice {
                player: _,
                object,
                cast,
            }
            | PendingChoice::CastCostChoice {
                player: _,
                object,
                cast,
                step: _,
            }
            | PendingChoice::SpellMode {
                chosen_modes: _,
                player: _,
                object,
                cast,
            } => {
                self.mark_object(*object);
                self.walk_cast_choices(cast);
            }
            PendingChoice::ActivationX {
                player: _,
                source,
                ability_index: _,
                ability,
                copiable_ability: _,
            }
            | PendingChoice::ActivationHybrid {
                player: _,
                source,
                ability_index: _,
                ability,
                copiable_ability: _,
                x: _,
                hybrid: _,
            }
            | PendingChoice::ActivationUnattach {
                player: _,
                source,
                ability_index: _,
                ability,
                copiable_ability: _,
                x: _,
                options: _, // vouched candidates for the current decision
            } => {
                match *source {
                    ActivationSource::Permanent(permanent) => self.mark_permanent(permanent),
                    ActivationSource::Card(card) => {
                        self.mark_object(self.game.state.object_of(card))
                    }
                }
                self.mark_ability_grant(ability.acquired);
            }
            PendingChoice::ChooseTargets {
                targeting,
                legal_targets: _, // vouched candidate list for the current decision
            } => self.walk_spell_targeting(targeting),
            PendingChoice::DivideAmount {
                player: _,
                slots: _,
                next: _,
                remaining: _,
                parent,
            } => match parent.as_ref() {
                DivisionParent::Spell(targeting) => self.walk_spell_targeting(targeting),
                DivisionParent::Activation(targeting) => self.walk_activated_targeting(targeting),
                DivisionParent::Trigger { targets, .. } => {
                    for &target in &targets.answers.chosen {
                        self.mark_target(target);
                    }
                }
            },
        }
    }

    fn walk_payment(&mut self, payment: &Payment, is_current: bool) {
        let Payment {
            operation,
            owed,
            receipt,
            stage: _,
        } = payment;
        match operation {
            Operation::Spell {
                object,
                cast,
                next_spell_costs: _,
            } => {
                self.mark_object(*object);
                self.walk_cast_choices(cast);
            }
            Operation::Activation {
                source,
                ability_index: _,
                ability,
                copiable_ability: _,
                answers,
                x: _,
            } => {
                self.walk_activation_source(*source);
                self.mark_ability_grant(ability.acquired);
                for &target in &answers.chosen {
                    self.mark_target(target);
                }
            }
        }
        for (index, component) in owed.iter().enumerate() {
            self.walk_cost_component(component, is_current && index == 0);
        }
        receipt.visit_referenced_objects(|obj| self.mark_object(obj));
    }

    fn walk_cost_component(&mut self, component: &CostComponent, is_current: bool) {
        match component {
            CostComponent::TapPower { selected, .. } => {
                for &object in selected {
                    self.mark_object(object);
                }
            }
            CostComponent::Tap(..)
            | CostComponent::Discard
            | CostComponent::DiscardMatching(_)
            | CostComponent::ExileFromHand(_)
            | CostComponent::Sacrifice(..)
            | CostComponent::ReturnToHand(..)
            | CostComponent::Forage { .. }
            | CostComponent::ExileFromGraveyard { .. }
            | CostComponent::ExileFromGraveyardSymbols { .. }
            | CostComponent::Reveal(_)
            | CostComponent::Life(_)
            | CostComponent::LifeForMana(_)
            | CostComponent::RemoveSourceCounters(..)
            | CostComponent::AddCounters(..)
            | CostComponent::GetCounters(..)
            | CostComponent::DiscardAtRandom
            | CostComponent::DiscardHand
            | CostComponent::Loyalty(_)
            | CostComponent::Source(_)
            | CostComponent::Exile { .. }
            | CostComponent::Behold { .. }
            | CostComponent::BeholdChosenType { .. }
            | CostComponent::Blight(_)
            | CostComponent::Unattach(_)
            | CostComponent::Choose(_) => {}
            CostComponent::AnyOf(choices) => {
                for component in choices.iter().flatten() {
                    self.walk_cost_component(component, false);
                }
            }
            CostComponent::Mana { cost: _, help } => {
                let Help {
                    waterbend: _,
                    convoke: _,
                    improvise: _,
                    delve,
                } = help;
                self.mark_opt_object(*delve);
            }
            CostComponent::TapPays { tapped, options: _ } => self.mark_object(*tapped),
            CostComponent::RemoveCounters {
                choosing_from,
                eligible,
                ..
            } => {
                self.mark_opt_object(*choosing_from);
                if !is_current || choosing_from.is_some() {
                    for &object in eligible {
                        self.mark_object(object);
                    }
                }
            }
            CostComponent::ExileGrantor(object) | CostComponent::TapGrantor(object) => {
                self.mark_object(*object);
            }
        }
    }

    fn walk_payment_progress(&mut self, progress: &PaymentProgress, is_current: bool) {
        let PaymentProgress {
            committed: _,
            waterbend: _,
            player: _,
            owed,
            receipt,
            if_paid: _,
            if_declined: _,
            entry,
            spends,
            counters_on_decline,
            exiles_countered: _,
        } = progress;
        self.mark_opt_object(*entry);
        for (index, component) in owed.iter().enumerate() {
            self.walk_cost_component(component, is_current && index == 0);
        }
        receipt.visit_referenced_objects(|obj| self.mark_object(obj));
        if let Some(key) = spends {
            self.mark_ability_key(*key);
        }
        self.mark_opt_target(*counters_on_decline);
    }

    fn walk_suspended(&mut self, suspended: &SuspendedResolution, is_current: bool) {
        let SuspendedResolution { frame, decision } = suspended;
        self.walk_effect_frame(frame);
        self.walk_decision(decision, is_current);
    }

    fn walk_effect_frame(&mut self, frame: &EffectFrame) {
        let EffectFrame {
            program: _,
            follows_departure: _,
            copiable_ability: _,
            batch,
            iteration,
            remembered,
            inherited_from: _,
            source_transforms: _,
            source_identity,
            controller: _,
            resolving_controller: _,
            resolutions_this_turn: _,
            triggering_amount: _,
            kicked: _,
            x: _,
            spent,
            excess_damage: _,
            chosen_value: _,
            accepting: _,
            damaged_players: _,
            life_lost: _,
            cards_drawn: _,
            counters_removed: _,
            counters_moved: _,
            countered: _,
            applied_replacements,
            this_way,
            // A subset of `this_way`, marked with it.
            hidden_this_way: _,
            damaged,
            selected,
            unselected,
            selected_from: _,
            moved,
            moved_from,
            departed_pt,
            selected_revealed: _,
            selected_library_top: _,
            heads: _,
            die_result: _,
            counters_put: _,
            counters_put_on: _,
            iterating_colors: _,
            chosen,
            created,
            amassed,
            targets,
            active_requirement: _,
            context,
            attached,
            triggering_player: _,
            grantor,
            ability_key,
            ability_face: _,
            acquired,
            queue: _,
            completion,
        } = frame;

        if let Some(key) = ability_key {
            self.mark_ability_key(*key);
        }
        if let Some(batch) = batch {
            self.walk_event_batch(batch);
        }
        for ReplacementId { source, .. } in applied_replacements
            .iter()
            .flat_map(|applied| applied.iter())
        {
            self.mark_object(*source);
        }
        if let Some(TargetIteration {
            remaining,
            effects: _,
        }) = iteration
        {
            for ResolutionTarget {
                target,
                requirement: _,
                legal: _,
                division: _,
            } in remaining
            {
                self.mark_target(*target);
            }
        }
        for binding in remembered {
            self.walk_object_binding(binding);
        }
        if let Some(source) = source_identity {
            self.mark_object(source.object());
        }
        spent.visit_referenced_objects(|obj| self.mark_object(obj));
        for &object in this_way.iter().chain(damaged) {
            self.mark_object(object);
        }
        for &object in selected {
            self.mark_object(object);
        }
        for &object in unselected {
            self.mark_object(object);
        }
        for &object in moved {
            self.mark_object(object);
        }
        for departure in moved_from.iter() {
            self.mark_object(departure.object);
        }
        for departed in departed_pt.iter() {
            self.mark_object(departed.object);
        }
        self.mark_opt_object(*chosen);
        for &object in created {
            self.mark_object(object);
        }
        self.mark_opt_object(*amassed);
        for ResolutionTarget {
            target,
            requirement: _,
            legal: _,
            division: _,
        } in targets
        {
            self.mark_target(*target);
        }
        self.mark_opt_target(*context);
        self.mark_opt_object(*attached);
        self.mark_opt_object(*grantor);
        self.mark_opt_grant_key(*acquired);
        self.walk_frame_completion(completion);
    }

    fn walk_frame_completion(&mut self, completion: &FrameCompletion) {
        match completion {
            FrameCompletion::Priority
            | FrameCompletion::Ability(_)
            | FrameCompletion::Continue
            | FrameCompletion::PlayLand { .. }
            | FrameCompletion::EndTurn => {}
            FrameCompletion::TurnFaceUp(object) => self.mark_object(*object),
            FrameCompletion::StateBased { next } => self.walk_frame_completion(next),
            FrameCompletion::CostStep { payment, delve } => {
                self.walk_payment(payment, false);
                if let Some(object) = delve {
                    self.mark_object(*object);
                }
            }
            FrameCompletion::DiscardDuringResolution(caller) => self.walk_suspended(caller, false),
            FrameCompletion::Paid { player: _, payment } => self.walk_payment(payment, false),
            FrameCompletion::Activated {
                ability,
                source_after_cost,
                ..
            } => {
                self.walk_activated_ability_on_stack(ability);
                self.mark_opt_object(*source_after_cost);
            }
            FrameCompletion::Frame(frame)
            | FrameCompletion::Selection(frame)
            | FrameCompletion::Pass(frame)
            | FrameCompletion::ResolutionPayment(frame) => self.walk_effect_frame(frame),
            FrameCompletion::Connive { frame, remaining } => {
                for &object in remaining {
                    self.mark_object(object);
                }
                self.walk_effect_frame(frame);
            }
            FrameCompletion::Event { event, frame } => {
                self.walk_game_event(event);
                self.walk_effect_frame(frame);
            }
            FrameCompletion::Decision(caller) => self.walk_suspended(caller, false),
            FrameCompletion::ManaOutput(output) => {
                self.mark_opt_object(output.source);
                self.walk_effect_frame(&output.caller);
                if let Some(resume) = &output.resume {
                    self.walk_decision(resume, false);
                }
            }
            FrameCompletion::Spell { object, attach_to } => {
                self.mark_object(*object);
                self.mark_opt_object(attach_to.and_then(AttachmentTarget::object));
            }
        }
    }

    fn walk_event_batch(&mut self, batch: &EventBatch) {
        let EventBatch {
            lifelink_proposed: _,
            has_mill: _,
            events,
            cursor: _,
            binding,
        } = batch;
        for pending in events {
            let PendingEvent {
                event,
                sacrifice,
                applied,
                instead,
                ..
            } = pending;
            if let Some(instead) = instead {
                self.walk_effect_frame(instead);
            }
            match event {
                ProposedEvent::Damage {
                    source,
                    target,
                    amount: _,
                    combat: _,
                } => {
                    self.mark_opt_object(*source);
                    match target {
                        ProposedDamageTarget::Player(_) => {}
                        ProposedDamageTarget::Object(object) => self.mark_object(*object),
                    }
                }
                ProposedEvent::LifeChange { lifelink, .. } => self.mark_opt_object(*lifelink),
                ProposedEvent::PlayerCounterChange { .. } => {}
                ProposedEvent::Destroy { target, .. }
                | ProposedEvent::Sacrifice { target }
                | ProposedEvent::CounterChange { target, .. } => self.mark_object(*target),
                ProposedEvent::CreateTokens {
                    definition: _,
                    controller: _,
                    count: _,
                    added: _,
                    entry,
                } => self.walk_zone_entry(entry),
                ProposedEvent::ZoneMove {
                    object_id,
                    from: _,
                    to: _,
                    entry,
                } => {
                    self.mark_object(*object_id);
                    self.walk_zone_entry(entry);
                }
                ProposedEvent::Draw { .. } | ProposedEvent::Mill { .. } => {}
                ProposedEvent::Connive { conniver, .. } => self.mark_object(*conniver),
            }
            if let Some((object, _)) = sacrifice {
                self.mark_object(*object);
            }
            for ReplacementId { source, .. } in applied {
                self.mark_object(*source);
            }
        }
        match binding {
            EventBinding::None
            | EventBinding::CountersPut
            | EventBinding::CountersMoved
            | EventBinding::Surveil
            | EventBinding::ThisWay
            | EventBinding::Milled
            | EventBinding::Destroyed
            | EventBinding::OwnSacrifices
            | EventBinding::LifeLost
            | EventBinding::LifeExchange { .. }
            | EventBinding::Damage { .. }
            | EventBinding::Deaths
            | EventBinding::Combat
            | EventBinding::Shuffle { .. }
            | EventBinding::Bending { .. }
            | EventBinding::Created { .. }
            | EventBinding::Amass
            | EventBinding::Connive
            | EventBinding::Draw { .. } => {}
            EventBinding::Countered { by, exiled } => {
                self.mark_opt_object(*by);
                for object in exiled {
                    self.mark_object(*object);
                }
            }
            EventBinding::Exploit { exploiter } => self.mark_object(*exploiter),
            EventBinding::Moved {
                linked,
                shuffle: _,
                library_end: _,
                reveal: _,
                attacking: _,
            } => {
                if let Some((linked_source, _)) = linked {
                    self.mark_linked_ability_source(*linked_source);
                }
            }
            EventBinding::ExileLinked {
                actor: _,
                grantee: _,
                source,
                until: _,
                terms: _,
            } => self.mark_opt_object(*source),
        }
    }

    fn walk_zone_entry(&mut self, entry: &ZoneEntry) {
        let ZoneEntry {
            chosen: _,
            discard,
            cast_from: _,
            resolving_adventure: _,
            resolved_spell: _,
            adventure_player: _,
            rebound: _,
            profile: _,
            prepared: _,
            shuffle_library: _,
            library_end: _,
            tapped: _,
            entry_modifications: _,
            counters: _,
            spell,
            controller: _,
            face_down: _,
            face,
            entry_copy: _,
            attached_to,
            attack_target,
            enters_attacking: _,
            blocked_attacker,
            library_departure: _,
        } = entry;
        if let Some(cause) = discard {
            match cause {
                DiscardCause::Effect {
                    controller: _,
                    source,
                } => self.mark_opt_object(*source),
                DiscardCause::Cost(_) | DiscardCause::Cleanup => {}
            }
        }
        if let Some(spell) = spell.as_deref() {
            let SpellEntry {
                kicked: _,
                x: _,
                payment,
                cast_from: _,
                cast_keyword: _,
            } = spell;
            if let Some(receipt) = payment {
                receipt.visit_referenced_objects(|obj| self.mark_object(obj));
            }
        }
        match face {
            EntryFace::Front
            | EntryFace::Transformed
            | EntryFace::ModalBack
            | EntryFace::FaceDown => {}
            EntryFace::Melded { partner, result: _ } => self.mark_card(*partner),
        }
        self.mark_opt_object(attached_to.and_then(AttachmentTarget::object));
        self.mark_opt_attack_target(*attack_target);
        self.mark_opt_object(*blocked_attacker);
    }

    fn walk_decision(&mut self, decision: &Decision, is_current: bool) {
        match decision {
            Decision::ChooseConniver {
                candidates, others, ..
            } => {
                for &object in candidates.iter().chain(others) {
                    self.mark_object(object);
                }
            }
            Decision::OrderMeldedCards { player: _, cards } => {
                for &card in cards {
                    self.mark_card(card);
                }
            }
            Decision::AssignCombatDamage {
                player: _,
                attacker,
                blocker,
                minimum: _,
                remaining: _,
                last: _,
                pass: _,
                assigned: _,
            } => {
                self.mark_object(*attacker);
                self.mark_object(*blocker);
            }
            Decision::OrderReplacement {
                player: _,
                candidates,
            } => {
                for candidate in candidates {
                    self.mark_object(candidate.source());
                }
            }
            Decision::EnterAttacking {
                player: _,
                object,
                defenders,
            } => {
                self.mark_object(*object);
                if !is_current {
                    for &defender in defenders {
                        self.mark_attack_target(defender);
                    }
                }
            }
            Decision::EnterAsCopy {
                player: _,
                object_id,
                candidates,
                replacement_index: _,
            } => {
                self.mark_object(*object_id);
                if !is_current {
                    for &target in candidates {
                        self.mark_target(target);
                    }
                }
            }
            Decision::OrderEntryChoices {
                player: _,
                questions,
            } => {
                for question in questions {
                    self.mark_object(question.entrant());
                    self.walk_decision(&question.decision, false);
                }
            }
            Decision::Proliferate {
                candidates, chosen, ..
            } => {
                for &target in candidates.iter().chain(chosen) {
                    self.mark_target(target);
                }
            }
            Decision::AttachOnEntry {
                aura, candidates, ..
            } => {
                self.mark_object(*aura);
                for &target in candidates {
                    self.mark_target(target);
                }
            }
            Decision::EachPlayerMay { .. } => {}
            Decision::ChooseEntryValue {
                player: _,
                question: EntryQuestion { object, kind: _ },
                scope: _,
                bid: _,
            } => {
                if let Some(object) = object {
                    self.mark_object(*object);
                }
            }
            Decision::NameCard {
                player: _,
                after,
                names: _,
                scope: _,
            } => match after {
                AfterNaming::Exile {
                    player: _,
                    count: _,
                } => {}
                AfterNaming::Entry {
                    question: EntryQuestion { object, kind: _ },
                } => {
                    if let Some(object) = object {
                        self.mark_object(*object);
                    }
                }
            },
            Decision::ChoosePaymentX { .. }
            | Decision::SearchNamed { .. }
            | Decision::DistributeCounters { .. }
            | Decision::DiscardFromRevealedHand { .. }
            | Decision::ChooseOption { .. }
            | Decision::Learn { .. } => {}
            Decision::Discard { selected, .. } => {
                for &object in selected {
                    self.mark_object(object);
                }
            }
            Decision::Payment(progress) | Decision::Behold(progress) => {
                self.walk_payment_progress(progress, is_current)
            }
            Decision::ManaSpend {
                player: _,
                cost: _,
                spent,
                completion,
            } => {
                spent.visit_referenced_objects(|obj| self.mark_object(obj));
                match completion.as_ref() {
                    SpendCompletion::Announced(payment) => self.walk_payment(payment, false),
                    SpendCompletion::Upfront(inner) => self.walk_decision(inner, false),
                    SpendCompletion::Resolution(progress) => {
                        self.walk_payment_progress(progress, false)
                    }
                    SpendCompletion::Foretell(card) | SpendCompletion::Suspend(card) => {
                        self.mark_card(*card)
                    }
                }
            }
            Decision::ManaUpfront {
                permanent,
                activation,
                resume,
                ..
            } => {
                self.mark_permanent(*permanent);
                activation
                    .chosen
                    .visit_referenced_objects(|obj| self.mark_object(obj));
                if let Some(resume) = resume.as_deref() {
                    self.walk_decision(resume, false);
                }
            }
            Decision::ManaChoice {
                player: _,
                choices: _,
                production,
                resume,
            } => {
                match production {
                    ManaProduction::Output {
                        source,
                        tapped: _,
                        then: _,
                    } => self.mark_opt_object(*source),
                    ManaProduction::Bonus {
                        source,
                        tapped,
                        produced: _,
                        pending,
                    } => {
                        self.mark_object(*source);
                        self.mark_object(*tapped);
                        for PendingManaBonus { source, .. } in pending {
                            self.mark_object(*source);
                        }
                    }
                }
                if let Some(resume) = resume.as_deref() {
                    self.walk_decision(resume, false);
                }
            }
            Decision::ChooseObject {
                player: _,
                clause: _,
                excluded,
                optional: _,
                effect: _,
            } => {
                for &id in excluded {
                    self.mark_permanent(id);
                }
            }
            Decision::SelectObjects {
                origin: _,
                player: _,
                from: _,
                pool,
                look: _,
                may: _,
                distinct_names: _,
                candidates,
                selected,
                max_total_mana_value: _,
                slots: _,
                min: _,
                max: _,
                effects: _,
                if_declined: _,
                walk,
            } => {
                if let Some(walk) = walk {
                    for &object in walk.chosen.iter().chain(&walk.unchosen) {
                        self.mark_object(object);
                    }
                }
                if !is_current {
                    for &object in pool {
                        self.mark_object(object);
                    }
                    for &object in candidates {
                        self.mark_object(object);
                    }
                } else {
                    for &object in pool {
                        if !candidates.contains(&object) {
                            self.mark_object(object);
                        }
                    }
                }
                for &object in selected {
                    self.mark_object(object);
                }
            }
            Decision::Scry {
                player: _,
                looked,
                remaining,
                top,
                bottom,
            } => {
                for &object in looked.iter().chain(remaining).chain(top).chain(bottom) {
                    self.mark_object(object);
                }
            }
            Decision::ManifestDread { player: _, looked } => {
                for &object in looked {
                    self.mark_object(object);
                }
            }
            Decision::Surveil {
                player: _,
                looked,
                graveyard,
            } => {
                for &object in looked.iter().chain(graveyard) {
                    self.mark_object(object);
                }
            }
            Decision::OrderLibrary {
                player: _,
                object_ids,
                next: _,
                end: _,
            } => {
                for &object in object_ids {
                    self.mark_object(object);
                }
            }
            Decision::OrderSpellCopies {
                spell, recipients, ..
            } => {
                self.mark_target(*spell);
                for &object in recipients {
                    self.mark_object(object);
                }
            }
            Decision::OpponentSplitsRevealed {
                player: _,
                owner: _,
                revealed,
                chosen,
                remaining: _,
                effects: _,
            } => {
                for &object in revealed.iter().chain(chosen) {
                    self.mark_object(object);
                }
            }
            Decision::CastDuringResolution {
                player: _,
                offer:
                    CastOffer {
                        cards,
                        predicate: _,
                        below: _,
                        budget: _,
                        remaining: _,
                        cost: _,
                        leave_stack: _,
                        if_none_cast: _,
                        leftover,
                        spending: _,
                        play_lands: _,
                        keyword: _,
                    },
                spends,
            } => {
                match cards {
                    OfferedCards::Zone(_) => {}
                    OfferedCards::Library(objects) => {
                        for &object in objects {
                            self.mark_object(object);
                        }
                    }
                    OfferedCards::ExiledWith { source, owner: _ } => {
                        self.mark_linked_ability_source(*source)
                    }
                    // Cards with somewhere to go afterwards stay marked while
                    // their decision is current; others fold alike copies.
                    OfferedCards::Objects(objects) if !is_current || !leftover.is_stay() => {
                        for &object in objects {
                            self.mark_object(object);
                        }
                    }
                    OfferedCards::Objects(_) => {}
                }
                if let Leftover::Bottom(exiled) = leftover {
                    for &item in exiled {
                        self.mark_object(item);
                    }
                }
                if let Some(key) = spends {
                    self.mark_ability_key(*key);
                }
            }
            Decision::ExileLinked {
                player: _,
                owner: _,
                zone: _,
                predicate: _,
                up_to: _,
                until: _,
                terms: _,
                grantee: _,
                source,
            } => self.mark_opt_object(*source),
            Decision::PartitionPiles {
                player: _,
                looked,
                next: _,
                face_up,
                public: _,
            } => {
                for &object in looked.iter().chain(face_up) {
                    self.mark_object(object);
                }
            }
            Decision::ChoosePile {
                player: _,
                owner: _,
                looked,
                face_up,
                public: _,
            } => {
                for &object in looked.iter().chain(face_up) {
                    self.mark_object(object);
                }
            }
            Decision::Retarget {
                player: _,
                object,
                chosen,
                may_keep: _,
            } => {
                match object {
                    super::retarget::Retargeted::Stack(target) => self.mark_target(*target),
                    super::retarget::Retargeted::Copy(copy) => {
                        self.walk_stack_object(&copy.stacked);
                    }
                }
                for &target in chosen {
                    self.mark_target(target);
                }
            }
            Decision::LegendRule {
                player: _,
                groups,
                keep,
            } => {
                let start = usize::from(is_current);
                for group in groups.iter().skip(start) {
                    for &object in group {
                        self.mark_object(object);
                    }
                }
                for &object in keep {
                    self.mark_object(object);
                }
            }
        }
    }
}

/// Settled permanent `spell_entry` summary: whether it was paid, whether it
/// was kicked, its announced X, and the zone it was cast from.
fn settled_spell_entry_key(
    entry: Option<&SpellEntry>,
) -> (
    bool,
    bool,
    u8,
    Option<ZoneType>,
    Option<crate::state::permission::PlayKeyword>,
) {
    match entry {
        None => (false, false, 0, None, None),
        Some(SpellEntry {
            kicked,
            x,
            payment,
            cast_from,
            cast_keyword,
        }) => (payment.is_some(), *kicked, *x, *cast_from, *cast_keyword),
    }
}

/// Cheap, pre-layer permanent record comparison with exhaustive destructuring.
/// History, summoning sickness and layer ordering are checked separately.
fn same_permanent_record_cheap(left: &Permanent, right: &Permanent) -> bool {
    let Permanent {
        chosen,
        transforms,
        entered_face_down,
        id: _,     // unique public id
        object: _, // unique object id (compared via Object::same_object_identity)
        controller,
        control_differs_from_entry,
        tapped,
        phased_out,
        designations,
        class_level,
        chosen_modes,
        chosen_modes_this_turn,
        without_continuous_control: _, // checked with layered characteristics
        damage,
        deathtouch_damage,
        history: _, // checked by the history reader gate
        entry_turn: _,
        counters,
        keyword_counter_timestamps,
        timestamp: _, // checked via layered static_abilities
        attacking,
        spell_entry,
        attached_to,
        spent_abilities,
        loyalty_activated_this_turn,
    } = left;
    let Permanent {
        chosen: r_chosen,
        transforms: r_transforms,
        entered_face_down: r_entered_face_down,
        id: _,
        object: _,
        controller: r_controller,
        control_differs_from_entry: r_control_differs_from_entry,
        tapped: r_tapped,
        phased_out: r_phased_out,
        designations: r_designations,
        class_level: r_class_level,
        chosen_modes: r_chosen_modes,
        chosen_modes_this_turn: r_chosen_modes_this_turn,
        without_continuous_control: _,
        damage: r_damage,
        deathtouch_damage: r_deathtouch,
        history: _,
        entry_turn: _,
        counters: r_counters,
        keyword_counter_timestamps: r_kw_ts,
        timestamp: _,
        attacking: r_attacking,
        spell_entry: r_spell_entry,
        attached_to: r_attached_to,
        spent_abilities: r_spent,
        loyalty_activated_this_turn: r_loyalty_activated,
    } = right;

    // Keyword counters carry timestamps that order layer 6 effects (CR 613.7c).
    if !keyword_counter_timestamps.is_empty() || !r_kw_ts.is_empty() {
        return false;
    }

    chosen == r_chosen
        && transforms == r_transforms
        && entered_face_down == r_entered_face_down
        && controller == r_controller
        && control_differs_from_entry == r_control_differs_from_entry
        && tapped == r_tapped
        && phased_out == r_phased_out
        && designations == r_designations
        && class_level == r_class_level
        && chosen_modes == r_chosen_modes
        && chosen_modes_this_turn == r_chosen_modes_this_turn
        && damage == r_damage
        && deathtouch_damage == r_deathtouch
        && counters == r_counters
        && attacking == r_attacking
        && settled_spell_entry_key(spell_entry.as_deref())
            == settled_spell_entry_key(r_spell_entry.as_deref())
        && attached_to == r_attached_to
        && spent_abilities == r_spent
        && loyalty_activated_this_turn == r_loyalty_activated
}

/// This turn's once-each-turn activations of `object`, without the source.
fn spent_activations(
    turn: &TurnState,
    object: ObjectId,
) -> impl Iterator<Item = (AbilitySet, AbilitySlot, u32)> + '_ {
    turn.ability_uses_this_turn
        .iter()
        .filter(move |(key, _)| {
            key.source == object && matches!(key.slot, AbilitySlot::Activated(_))
        })
        .map(|(key, count)| (key.set, key.slot, count))
}

fn distinguishes_damage_history(
    reads: HistoryReads,
    left: PermanentHistory,
    right: PermanentHistory,
) -> bool {
    left != right
        && left
            .differences(right)
            .any(|flag| reads.reads_permanent(flag))
}

/// A possession gate such as "as long as ..., this creature has [trigger]".
fn grants_only_own_triggers(ability: &StaticAbility) -> bool {
    matches!(
        ability,
        StaticAbility::Continuous(continuous)
            if continuous.scope == StaticScope::This
                && continuous
                    .modifications
                    .iter()
                    .all(|modification| matches!(modification, Modification::GrantTriggered(_)))
    )
}

fn normalize_own_grant_key(key: GrantKey, id: PermanentId) -> GrantKey {
    if key.grantor() == Some(id) {
        let mut normalized = GrantKey::new(None, Timestamp(0), key.static_slot());
        normalized.donor = key.donor;
        normalized
    } else {
        key
    }
}

/// Compare two layered views in place, masking `GrantKey`s each permanent
/// granted itself so two copies behind the same possession gate compare equal
/// without cloning `Characteristics`. Destructured without `..` to stay
/// fail-closed if new fields are added.
fn same_characteristics_ignoring_own_grantor(
    left: &Characteristics,
    left_id: PermanentId,
    right: &Characteristics,
    right_id: PermanentId,
) -> bool {
    let Characteristics {
        name_set: l_name_set,
        creature_types_set: l_ct_set,
        is_legendary: l_legendary,
        is_animated: l_animated,
        types: l_types,
        keywords: l_keywords,
        keyword_grants: l_keyword_grants,
        firebending: l_firebending,
        abilities_lost: l_abilities_lost,
        exempt_sbas: l_exempt_sbas,
        power: l_power,
        toughness: l_toughness,
        source_history_reads: l_history_reads,
        details: l_details,
    } = left;
    let Characteristics {
        name_set: r_name_set,
        creature_types_set: r_ct_set,
        is_legendary: r_legendary,
        is_animated: r_animated,
        types: r_types,
        keywords: r_keywords,
        keyword_grants: r_keyword_grants,
        firebending: r_firebending,
        abilities_lost: r_abilities_lost,
        exempt_sbas: r_exempt_sbas,
        power: r_power,
        toughness: r_toughness,
        source_history_reads: r_history_reads,
        details: r_details,
    } = right;
    if l_name_set != r_name_set
        || l_ct_set != r_ct_set
        || l_legendary != r_legendary
        || l_animated != r_animated
        || l_types != r_types
        || l_keywords != r_keywords
        || l_keyword_grants != r_keyword_grants
        || l_firebending != r_firebending
        || l_abilities_lost != r_abilities_lost
        || l_exempt_sbas != r_exempt_sbas
        || l_power != r_power
        || l_toughness != r_toughness
        || l_history_reads != r_history_reads
    {
        return false;
    }
    if Arc::ptr_eq(l_details, r_details) || l_details == r_details {
        return true;
    }
    if l_details.static_abilities.is_empty() {
        return false;
    }
    let CharacteristicDetails {
        mana_abilities: l_mana,
        triggered_mana_abilities: l_trig_mana,
        colors: l_colors,
        static_abilities: l_statics,
        triggered_abilities: l_triggers,
        name: l_name,
        subtypes: l_subtypes,
        added_subtypes: l_added_subtypes,
        creature_types: l_creature_types,
        ward: l_ward,
        activated_abilities: l_activated,
    } = l_details.as_ref();
    let CharacteristicDetails {
        mana_abilities: r_mana,
        triggered_mana_abilities: r_trig_mana,
        colors: r_colors,
        static_abilities: r_statics,
        triggered_abilities: r_triggers,
        name: r_name,
        subtypes: r_subtypes,
        added_subtypes: r_added_subtypes,
        creature_types: r_creature_types,
        ward: r_ward,
        activated_abilities: r_activated,
    } = r_details.as_ref();
    l_mana == r_mana
        && l_trig_mana == r_trig_mana
        && l_colors == r_colors
        && l_statics == r_statics
        && l_name == r_name
        && l_subtypes == r_subtypes
        && l_added_subtypes == r_added_subtypes
        && l_creature_types == r_creature_types
        && l_ward == r_ward
        && l_activated == r_activated
        && l_triggers.len() == r_triggers.len()
        && l_triggers.iter().zip(r_triggers.iter()).all(|(lt, rt)| {
            let EffectiveTrigger {
                origin: l_origin,
                inherited_from: l_inherited,
                acquired: l_acquired,
                slot: l_slot,
                ability: l_ability,
                program: l_program,
            } = lt;
            let EffectiveTrigger {
                origin: r_origin,
                inherited_from: r_inherited,
                acquired: r_acquired,
                slot: r_slot,
                ability: r_ability,
                program: r_program,
            } = rt;
            l_origin == r_origin
                && l_inherited == r_inherited
                && l_acquired.map(|grant| normalize_own_grant_key(grant.key, left_id))
                    == r_acquired.map(|grant| normalize_own_grant_key(grant.key, right_id))
                && l_slot == r_slot
                && l_ability == r_ability
                && l_program == r_program
        })
}

fn can_become_creature(view: &Characteristics) -> bool {
    view.activated_abilities
        .iter()
        .any(|ability| ability.effects.iter().any(Effect::may_become_creature))
        || view.triggered_abilities.iter().any(|trigger| {
            trigger
                .ability
                .trigger_rule()
                .program
                .all_effects()
                .any(Effect::may_become_creature)
        })
        || view.static_abilities.iter().any(|ability| match ability {
            StaticAbility::Continuous(continuous) => continuous
                .modifications
                .iter()
                .any(Modification::grants_creature_type),
            StaticAbility::TypeGrant(grant) => grant.types.contains(&CardType::Creature),
            _ => false,
        })
}

/// Objects for one `ReferenceCensus`, each listed once in first-seen order.
#[derive(Default)]
struct WatchList {
    objects: SmallVec<[ObjectId; 16]>,
    slots: BTreeMap<ObjectId, usize>,
}

impl WatchList {
    /// The object's census slot, adding it on first sight.
    fn slot(&mut self, object: ObjectId) -> usize {
        if self.slots.is_empty() {
            if let Some(slot) = self.objects.iter().position(|&watched| watched == object) {
                return slot;
            }
            let slot = self.objects.len();
            if slot < self.objects.inline_size() {
                self.objects.push(object);
                return slot;
            }
            self.slots
                .extend(self.objects.iter().enumerate().map(|(i, &o)| (o, i)));
        }
        *self.slots.entry(object).or_insert_with(|| {
            self.objects.push(object);
            self.objects.len() - 1
        })
    }
}

/// Candidate counts up to this are compared pairwise inline; larger sets sort
/// by key hash first.
const FOLD_INLINE: usize = 8;
pub(super) type Representatives = SmallVec<[Option<usize>; FOLD_INLINE]>;

/// Deterministic FNV-1a hasher (no `RandomState`): bucket order never feeds
/// gameplay, but a fixed hash keeps runs reproducible.
struct FnvHasher(u64);

impl FnvHasher {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    fn word(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(Self::PRIME);
        self.0 ^= self.0 >> 32;
    }
}

impl std::hash::Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.word(u64::from(byte));
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.word(u64::from(value));
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.word(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.word(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.word(value as u64);
    }
}

#[inline]
fn hash_of<T: std::hash::Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = FnvHasher(FnvHasher::OFFSET);
    value.hash(&mut hasher);
    std::hash::Hasher::finish(&hasher)
}

/// Hash of every cheap field `same_object_identity` and
/// `same_permanent_record_cheap` compare. Equal permanents always share a
/// fingerprint; unequal ones may collide, so equal fingerprints are still
/// verified by `same_object_pair_cheap`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PermanentFingerprint(u64);

/// Cheap bucket key for a foldable subject: the exact zone (`None` for
/// outside-game sideboard cards) plus a hash of its cheap state.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SubjectKey {
    zone: Option<ZoneType>,
    fingerprint: u64,
}

impl SubjectKey {
    #[inline]
    fn is_permanent(self) -> bool {
        self.zone == Some(ZoneType::Battlefield)
    }
}

/// Invariant parts of a foldable `Action` (everything except the object or
/// permanent it names). Shared by action bucketing and alias resolution so
/// both agree on which actions may fold together.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ActionShell {
    TapForMana {
        player: PlayerId,
    },
    ActivateAbility {
        player: PlayerId,
        ability_index: usize,
    },
    WaterbendTap {
        player: PlayerId,
    },
    PlayLand {
        player: PlayerId,
        profile: SpellProfile,
        route: Option<PlayRoute>,
    },
    CastSpell {
        player: PlayerId,
        profile: SpellProfile,
        route: Option<PlayRoute>,
    },
    ActivateCardAbility {
        player: PlayerId,
        ability_index: usize,
    },
    Foretell {
        player: PlayerId,
    },
    Suspend {
        player: PlayerId,
    },
    ChooseTargetPermanent {
        player: PlayerId,
    },
    ChooseTargetGraveyard {
        player: PlayerId,
    },
    SelectCard {
        player: PlayerId,
    },
    LearnDiscard {
        player: PlayerId,
    },
    LearnTakeLesson {
        player: PlayerId,
    },
    DeclareBlocker {
        player: PlayerId,
        blocker: PermanentId,
    },
}

#[derive(Clone, Copy)]
enum FoldSubject {
    Permanent(PermanentId),
    ZoneCard(ObjectId, Option<ZoneType>),
    Sideboard(ObjectId),
    SelectCard(ObjectId),
}

/// Cheap bucket key for foldable actions. Two actions can fold only if they
/// share both their invariant shell and cheap subject bucket.
type FoldKey = (ActionShell, SubjectKey);

/// Decompose a foldable action into its invariant shell and the subject it
/// names. Face-down `TurnFaceUp`, library/stack targets, `ChooseMode`,
/// `ScryCard`, `ChooseTrigger`, `PassPriority`, `PayCost`, `Decline`, and
/// `DeclareAttacker` / `DeclareBlocker(None)` never fold and return `None`.
fn decompose_foldable_action(action: &Action) -> Option<(ActionShell, FoldSubject)> {
    match *action {
        Action::TapForMana { player, permanent } => Some((
            ActionShell::TapForMana { player },
            FoldSubject::Permanent(permanent),
        )),
        Action::ActivateAbility {
            player,
            permanent,
            ability_index,
        } => Some((
            ActionShell::ActivateAbility {
                player,
                ability_index,
            },
            FoldSubject::Permanent(permanent),
        )),
        Action::WaterbendTap { player, permanent } => Some((
            ActionShell::WaterbendTap { player },
            FoldSubject::Permanent(permanent),
        )),
        Action::PlayLand {
            profile,
            player,
            object,
            route,
        } => Some((
            ActionShell::PlayLand {
                player,
                profile,
                route,
            },
            FoldSubject::ZoneCard(object, None),
        )),
        Action::CastSpell {
            profile,
            player,
            object,
            route,
        } => Some((
            ActionShell::CastSpell {
                player,
                profile,
                route,
            },
            FoldSubject::ZoneCard(object, None),
        )),
        Action::ActivateCardAbility {
            player,
            object,
            ability_index,
        } => Some((
            ActionShell::ActivateCardAbility {
                player,
                ability_index,
            },
            FoldSubject::ZoneCard(object, None),
        )),
        Action::Suspend { player, object } => Some((
            ActionShell::Suspend { player },
            FoldSubject::ZoneCard(object, Some(ZoneType::Hand)),
        )),
        Action::Foretell { player, object } => Some((
            ActionShell::Foretell { player },
            FoldSubject::ZoneCard(object, Some(ZoneType::Hand)),
        )),
        Action::ChooseTarget {
            player,
            target: Target::Permanent(permanent),
        } => Some((
            ActionShell::ChooseTargetPermanent { player },
            FoldSubject::Permanent(permanent),
        )),
        Action::ChooseTarget {
            player,
            target: Target::GraveyardCard(object),
        } => Some((
            ActionShell::ChooseTargetGraveyard { player },
            FoldSubject::ZoneCard(object, Some(ZoneType::Graveyard)),
        )),
        Action::SelectCard { player, object } => Some((
            ActionShell::SelectCard { player },
            FoldSubject::SelectCard(object),
        )),
        Action::LearnDiscard { player, object } => Some((
            ActionShell::LearnDiscard { player },
            FoldSubject::ZoneCard(object, Some(ZoneType::Hand)),
        )),
        Action::LearnTakeLesson { player, object } => Some((
            ActionShell::LearnTakeLesson { player },
            FoldSubject::Sideboard(object),
        )),
        Action::DeclareBlocker {
            player,
            blocker,
            attacker: Some(attacker),
        } => Some((
            ActionShell::DeclareBlocker { player, blocker },
            FoldSubject::Permanent(attacker),
        )),
        _ => None,
    }
}

impl Game {
    /// Pair each candidate with whether live rules state names it individually.
    pub(super) fn object_references<'a>(
        &'a self,
        objects: &'a [ObjectId],
    ) -> impl Iterator<Item = (ObjectId, bool)> + 'a {
        let census = ReferenceCensus::run(self, objects);
        objects
            .iter()
            .copied()
            .enumerate()
            .map(move |(index, object)| (object, census.is_named(index)))
    }

    /// Folded copies for the currently published action space, as
    /// `(surviving_action_index, folded_object)` pairs.
    pub fn action_aliases(&self) -> &[(usize, ObjectId)] {
        self.published_decision
            .as_ref()
            .and_then(|decision| decision.aliases.as_deref())
            .unwrap_or(&[])
    }

    /// Whether two objects in the same zone (or both outside the game) are
    /// game-indistinguishable: identical state, neither face down, no
    /// layer-ordering timestamp, and no live rules reference to either.
    pub fn interchangeable(&self, a: ObjectId, b: ObjectId) -> bool {
        if a == b {
            return true;
        }
        self.all_interchangeable(&[a, b])
    }

    /// Whether every object in `objects` belongs to one interchangeable class,
    /// running the reference census at most once.
    pub(crate) fn all_interchangeable(&self, objects: &[ObjectId]) -> bool {
        let Some((&first, rest)) = objects.split_first() else {
            return true;
        };
        if rest.is_empty() {
            return true;
        }
        let zone = self.state.zones.zone_of(first);
        if !rest
            .iter()
            .all(|&obj| self.state.zones.zone_of(obj) == zone)
        {
            return false;
        }
        if !self.same_object_state_cheap(zone, first, rest) {
            return false;
        }
        let census = ReferenceCensus::run(self, objects);
        if (0..objects.len()).any(|i| census.is_named(i)) {
            return false;
        }
        if zone == Some(ZoneType::Battlefield) {
            let Some(first_perm) = self.state.permanent_of(first) else {
                return false;
            };
            let Some(left_view) = self.foldable_permanent_view(first_perm) else {
                return false;
            };
            for &other in rest {
                let Some(other_perm) = self.state.permanent_of(other) else {
                    return false;
                };
                if !self.post_census_permanents_equivalent(first_perm, &left_view, other_perm) {
                    return false;
                }
            }
        }
        true
    }

    /// Whether two battlefield permanents are currently game-indistinguishable.
    pub(crate) fn interchangeable_permanents(&self, a: PermanentId, b: PermanentId) -> bool {
        if a == b {
            return true;
        }
        let (Some(oa), Some(ob)) = (self.permanent_object(a), self.permanent_object(b)) else {
            return false;
        };
        self.interchangeable(oa, ob)
    }

    /// Whether an interchangeable creature declined to attack earlier in the
    /// current declaration.
    pub(crate) fn declined_interchangeable_attacker(&self, attacker: PermanentId) -> bool {
        let Some(combat) = self.state.combat.as_deref() else {
            return false;
        };
        self.declined_interchangeable_permanent(attacker, &combat.declined_attackers)
    }

    /// Whether an interchangeable creature declined to block earlier in the
    /// current declaration.
    pub(crate) fn declined_interchangeable_blocker(&self, blocker: PermanentId) -> bool {
        let Some(combat) = self.state.combat.as_deref() else {
            return false;
        };
        self.declined_interchangeable_permanent(blocker, &combat.declined_blockers)
    }

    /// For each permanent in `candidates`, whether it is currently
    /// interchangeable with at least one distinct permanent in `anchors`.
    /// Filters pairs by cheap identity and permanent state before running at
    /// most one `ReferenceCensus`.
    pub(crate) fn interchangeable_with_any_permanent(
        &self,
        anchors: &[PermanentId],
        candidates: &[PermanentId],
    ) -> Vec<bool> {
        let mut matched = vec![false; candidates.len()];
        if anchors.is_empty() || candidates.is_empty() {
            return matched;
        }

        let mut anchor_info: Vec<(u64, PermanentId, ObjectId)> = Vec::with_capacity(anchors.len());
        for &anchor in anchors {
            if let Some((fingerprint, object)) = self.permanent_fingerprint(anchor) {
                anchor_info.push((fingerprint.0, anchor, object));
            }
        }
        if anchor_info.is_empty() {
            return matched;
        }
        let sorted = anchor_info.len() * candidates.len() > 16;
        if sorted {
            anchor_info.sort_unstable_by_key(|&(fingerprint, _, _)| fingerprint);
        }

        // (candidate index, anchor index into `anchor_info`, candidate id, candidate object)
        let mut pairs: Vec<(usize, usize, PermanentId, ObjectId)> = Vec::new();
        for (ci, &cand) in candidates.iter().enumerate() {
            let Some((cand_fingerprint, cand_object)) = self.permanent_fingerprint(cand) else {
                continue;
            };
            let first = if sorted {
                anchor_info.partition_point(|&(fingerprint, _, _)| fingerprint < cand_fingerprint.0)
            } else {
                0
            };
            for (ai, &(fingerprint, anchor, anchor_object)) in
                anchor_info.iter().enumerate().skip(first)
            {
                if sorted && fingerprint != cand_fingerprint.0 {
                    break;
                }
                if anchor == cand || fingerprint != cand_fingerprint.0 {
                    continue;
                }
                if self.same_object_pair_cheap(true, anchor_object, cand_object) {
                    pairs.push((ci, ai, cand, cand_object));
                }
            }
        }
        if pairs.is_empty() {
            return matched;
        }

        let mut watch = WatchList::default();
        let pair_slots: Vec<(usize, usize)> = pairs
            .iter()
            .map(|&(_, ai, _, cand_object)| {
                (watch.slot(anchor_info[ai].2), watch.slot(cand_object))
            })
            .collect();

        let census = ReferenceCensus::run(self, &watch.objects);
        if census.all_named() {
            return matched;
        }

        let mut anchor_views: Vec<Option<Option<Arc<Characteristics>>>> =
            vec![None; anchor_info.len()];
        for (&(ci, ai, cand, _), &(a_slot, c_slot)) in pairs.iter().zip(&pair_slots) {
            if matched[ci] || census.is_named(a_slot) || census.is_named(c_slot) {
                continue;
            }
            let anchor = anchor_info[ai].1;
            let view = anchor_views[ai]
                .get_or_insert_with(|| self.foldable_permanent_view(anchor))
                .as_ref();
            if let Some(anchor_view) = view {
                if self.post_census_permanents_equivalent(anchor, anchor_view, cand) {
                    matched[ci] = true;
                }
            }
        }
        matched
    }

    pub(crate) fn any_interchangeable_permanent(
        &self,
        anchors: &[PermanentId],
        candidates: &[PermanentId],
    ) -> bool {
        !anchors.is_empty()
            && !candidates.is_empty()
            && self
                .interchangeable_with_any_permanent(anchors, candidates)
                .into_iter()
                .any(|matched| matched)
    }

    fn declined_interchangeable_permanent(
        &self,
        candidate: PermanentId,
        declined: &[PermanentId],
    ) -> bool {
        self.any_interchangeable_permanent(declined, &[candidate])
    }

    /// Compare two battlefield permanents on their cheap permanent record,
    /// `attacks_this_turn` count, and combat role (same attacking status and
    /// neither already blocked or assigned blockers).
    fn same_permanent_state_cheap(
        &self,
        left_id: PermanentId,
        left: &Permanent,
        right_id: PermanentId,
        right: &Permanent,
    ) -> bool {
        if !same_permanent_record_cheap(left, right) {
            return false;
        }
        let reads = self.history_reads();
        if distinguishes_damage_history(reads, left.history, right.history) {
            return false;
        }
        let turn = &self.state.turn;
        if !spent_activations(turn, left.object).eq(spent_activations(turn, right.object)) {
            return false;
        }
        if reads.reads(HistoryReads::ATTACKS) {
            if turn.attack_count(left.object) != turn.attack_count(right.object) {
                return false;
            }
            if self.state.combat.as_deref().is_some_and(|combat| {
                combat.attacked.contains(&left.object) != combat.attacked.contains(&right.object)
            }) {
                return false;
            }
        }
        if reads.reads(HistoryReads::ENTRY)
            && left.entered_this_turn(turn.turn_number) != right.entered_this_turn(turn.turn_number)
        {
            return false;
        }
        if reads.reads(HistoryReads::ENTERED_PERMANENTS) {
            let entered_under = |object| {
                turn.entered_this_turn
                    .iter()
                    .find_map(|&(entered, seat)| (entered == object).then_some(seat))
            };
            if entered_under(left.object) != entered_under(right.object) {
                return false;
            }
        }
        self.same_combat_role(left_id, right_id)
    }

    /// Whether a drawn card is currently unlike its twins: a permanent or a
    /// stacked ability asks for "cards drawn this turn". Closed decklists read
    /// every history fact, so gating on the pool would split every draw.
    fn drawn_this_turn_matters(&self) -> bool {
        let reads = |facts: HistoryReads| facts.reads(HistoryReads::DRAWN);
        self.history_reads().reads(HistoryReads::DRAWN)
            && (self
                .state
                .permanents
                .iter()
                .enumerate()
                .any(|(index, slot)| {
                    slot.is_some()
                        && reads(
                            self.characteristics(PermanentId(index))
                                .source_history_reads,
                        )
                })
                || self.state.stack_objects.iter().any(|object| {
                    object.ability_kind().is_some()
                        && object
                            .source_definition_id()
                            .is_some_and(|id| reads(HistoryReads::definition(id)))
                }))
    }

    pub(crate) fn history_reads(&self) -> HistoryReads {
        if self.state.disclosure.is_open() {
            self.pool_history_reads.for_pool()
        } else {
            HistoryReads::ALL
        }
    }

    fn same_combat_role(&self, left: PermanentId, right: PermanentId) -> bool {
        let Some(combat) = self.state.combat.as_deref() else {
            return true;
        };
        let attacker_role = |id: PermanentId| {
            combat
                .attack_targets
                .iter()
                .find(|&&(a, _)| a == id)
                .map(|&(_, target)| target)
        };
        if attacker_role(left) != attacker_role(right) {
            return false;
        }
        let is_blocked = |id: PermanentId| {
            combat.blocked.contains(&id)
                || combat
                    .attacker_to_blockers
                    .get(&id)
                    .is_some_and(|blockers| !blockers.is_empty())
        };
        !is_blocked(left) && !is_blocked(right)
    }

    /// Cheap (pre-census, pre-layer) pair check for two objects that already
    /// share a zone/bucket (battlefield permanents when `is_permanent` is true,
    /// otherwise non-battlefield or sideboard cards).
    fn same_object_pair_cheap(&self, is_permanent: bool, left: ObjectId, right: ObjectId) -> bool {
        if is_permanent {
            let (Some(left_id), Some(right_id)) = (
                self.state.permanent_of(left),
                self.state.permanent_of(right),
            ) else {
                return false;
            };
            let (Some(left_perm), Some(right_perm)) = (
                self.state.permanents[left_id].as_ref(),
                self.state.permanents[right_id].as_ref(),
            ) else {
                return false;
            };
            self.state[left].same_object_identity(&self.state[right])
                && self.same_permanent_state_cheap(left_id, left_perm, right_id, right_perm)
        } else {
            let turn = &self.state.turn;
            let reads = self.history_reads();
            if reads.visible_arrival(turn, left) != reads.visible_arrival(turn, right) {
                return false;
            }
            self.state
                .entry_object(left)
                .same_object_identity(self.state.entry_object(right))
        }
    }

    /// Cheap (pre-census, pre-layer) object and permanent state check.
    /// `rest` is non-empty; face-down rejection is enforced by
    /// `same_object_identity` inside `same_object_pair_cheap`.
    fn same_object_state_cheap(
        &self,
        zone: Option<ZoneType>,
        first: ObjectId,
        rest: &[ObjectId],
    ) -> bool {
        let is_valid = |object: ObjectId| match zone {
            Some(_) => self.state.object(object).is_ok(),
            None => self.state.zones.is_latest(object),
        };
        if !is_valid(first) {
            return false;
        }
        let is_permanent = zone == Some(ZoneType::Battlefield);
        rest.iter().all(|&other| {
            is_valid(other) && self.same_object_pair_cheap(is_permanent, first, other)
        })
    }

    /// Layered characteristics for a battlefield permanent eligible to fold.
    /// A static ability that reaches beyond granting its bearer a triggered
    /// ability orders itself among other effects by its permanent's timestamp
    /// (CR 613.7), so that permanent never folds. A self-grant does not: an
    /// effect that removes it applies first whatever the timestamps (CR 613.8).
    fn foldable_permanent_view(&self, id: PermanentId) -> Option<Arc<Characteristics>> {
        let view = self.characteristics(id);
        view.static_abilities
            .iter()
            .all(grants_only_own_triggers)
            .then_some(view)
    }

    /// Post-census layered characteristics, static-ability rule, summoning
    /// sickness, and `power_up` turn-of-entry check for two unnamed battlefield
    /// permanents that already passed `same_object_pair_cheap`.
    fn post_census_permanents_equivalent(
        &self,
        left_id: PermanentId,
        left_view: &Arc<Characteristics>,
        right_id: PermanentId,
    ) -> bool {
        let Some(right_view) = self.foldable_permanent_view(right_id) else {
            return false;
        };
        if !Arc::ptr_eq(left_view, &right_view)
            && !same_characteristics_ignoring_own_grantor(left_view, left_id, &right_view, right_id)
        {
            return false;
        }
        let left = self.state.permanents[left_id].as_ref().unwrap();
        let right = self.state.permanents[right_id].as_ref().unwrap();
        // Summoning sickness matters for creatures (CR 302.6), non-lands
        // (Vehicles, Spacecraft), and self-animating lands. Plain lands played
        // this turn are interchangeable with earlier copies.
        if left.without_continuous_control != right.without_continuous_control
            && (left_view.is_creature() || !left_view.is_land() || can_become_creature(left_view))
        {
            return false;
        }
        let turn = &self.state.turn;
        let own = left_view.source_history_reads;
        if (own.reads(HistoryReads::ENTRY)
            && left.entered_this_turn(turn.turn_number)
                != right.entered_this_turn(turn.turn_number))
            || distinguishes_damage_history(own, left.history, right.history)
        {
            return false;
        }
        turn.counters_put_this_turn.is_empty()
            || !(self.history_reads().reads(HistoryReads::COUNTERS_PUT)
                || own.reads(HistoryReads::SOURCE_COUNTERS_PUT))
            || turn
                .counters_put_entries(left.object)
                .eq(turn.counters_put_entries(right.object))
    }

    /// Find `wanted` in `space`, falling back to `self.action_aliases()` when
    /// folding replaced `wanted`'s object with an interchangeable representative.
    pub(crate) fn resolve_action_index(
        &self,
        space: &ActionSpace,
        wanted: &Action,
    ) -> Option<usize> {
        if let Some(index) = space.actions.iter().position(|legal| legal == wanted) {
            return Some(index);
        }
        let (wanted_shell, subject) = decompose_foldable_action(wanted)?;
        let wanted_object = match subject {
            FoldSubject::Permanent(permanent) => self.permanent_object(permanent)?,
            FoldSubject::ZoneCard(object, _)
            | FoldSubject::Sideboard(object)
            | FoldSubject::SelectCard(object) => object,
        };
        for &(surviving_idx, alias_object) in self.action_aliases() {
            if alias_object != wanted_object {
                continue;
            }
            if let Some(surviving) = space.actions.get(surviving_idx) {
                if decompose_foldable_action(surviving)
                    .is_some_and(|(shell, _)| shell == wanted_shell)
                {
                    return Some(surviving_idx);
                }
            }
        }
        None
    }

    /// Whether the active decision allows folding `Action::SelectCard`.
    /// Exhaustive over `PendingChoice` and `Decision` (no wildcards) so a new
    /// ordered or positional decision fails to compile until classified.
    fn select_card_decision_allows_fold(&self) -> bool {
        if self.state.opening().is_some() {
            return true;
        }
        if let Some(choice) = &self.pending_choice {
            return match choice {
                PendingChoice::Pay { .. } | PendingChoice::HarmonizeTap { .. } => true,
                PendingChoice::ActivatedTarget { .. }
                | PendingChoice::AnnounceX { .. }
                | PendingChoice::AnnounceHybrid { .. }
                | PendingChoice::FreeCastChoice { .. }
                | PendingChoice::CastCostChoice { .. }
                | PendingChoice::AdditionalCost { .. }
                | PendingChoice::ActivationX { .. }
                | PendingChoice::ActivationHybrid { .. }
                | PendingChoice::ActivationUnattach { .. }
                | PendingChoice::SpellMode { .. }
                | PendingChoice::ChooseTargets { .. }
                | PendingChoice::DivideAmount { .. } => false,
            };
        }
        let Some(suspended) = &self.state.suspended_decision else {
            return false;
        };
        match suspended.decision {
            Decision::EnterAsCopy { .. }
            | Decision::SearchNamed { .. }
            | Decision::Payment(_)
            | Decision::Behold(_)
            | Decision::ManaUpfront { .. }
            | Decision::ChooseObject { .. }
            | Decision::SelectObjects { .. }
            | Decision::DiscardFromRevealedHand { .. }
            | Decision::CastDuringResolution { .. }
            | Decision::ExileLinked { .. }
            | Decision::Discard { .. }
            | Decision::LegendRule { .. } => true,
            Decision::OrderEntryChoices { .. }
            | Decision::EnterAttacking { .. }
            | Decision::ChooseEntryValue { .. }
            | Decision::Proliferate { .. }
            | Decision::EachPlayerMay { .. }
            | Decision::AttachOnEntry { .. }
            | Decision::ChooseConniver { .. }
            | Decision::OrderMeldedCards { .. }
            | Decision::AssignCombatDamage { .. }
            | Decision::OrderReplacement { .. }
            | Decision::NameCard { .. }
            | Decision::ChoosePaymentX { .. }
            | Decision::ManaSpend { .. }
            | Decision::ManaChoice { .. }
            | Decision::DistributeCounters { .. }
            | Decision::Scry { .. }
            | Decision::ManifestDread { .. }
            | Decision::Surveil { .. }
            | Decision::OrderLibrary { .. }
            | Decision::OrderSpellCopies { .. }
            | Decision::PartitionPiles { .. }
            | Decision::ChoosePile { .. }
            | Decision::OpponentSplitsRevealed { .. }
            | Decision::ChooseOption { .. }
            | Decision::Learn { .. }
            | Decision::Retarget { .. } => false,
        }
    }

    fn permanent_fingerprint(
        &self,
        permanent: PermanentId,
    ) -> Option<(PermanentFingerprint, ObjectId)> {
        let perm = self.state.permanents.get(permanent.0)?.as_ref()?;
        let obj = self.state.object(perm.object).ok()?;
        if obj.is_face_down() || !perm.keyword_counter_timestamps.is_empty() {
            return None;
        }
        // Mirrors `same_permanent_record_cheap`; fields it ignores stay out.
        let Permanent {
            chosen,
            transforms,
            entered_face_down,
            id: _,
            object: _,
            controller,
            control_differs_from_entry,
            tapped,
            phased_out,
            designations,
            class_level,
            chosen_modes,
            chosen_modes_this_turn,
            without_continuous_control: _,
            damage,
            deathtouch_damage,
            history: _,
            entry_turn: _,
            counters,
            keyword_counter_timestamps: _,
            timestamp: _,
            attacking,
            spell_entry,
            attached_to,
            spent_abilities,
            loyalty_activated_this_turn,
        } = perm;
        let settled_entry = settled_spell_entry_key(spell_entry.as_deref());
        let has_settled_entry = settled_entry != (false, false, 0, None, None);
        let mut hasher = FnvHasher(FnvHasher::OFFSET);
        let flags = u64::from(*tapped)
            | u64::from(*attacking) << 1
            | u64::from(*deathtouch_damage) << 2
            | u64::from(*control_differs_from_entry) << 3
            | u64::from(*entered_face_down) << 4
            | u64::from(*loyalty_activated_this_turn) << 5
            | u64::from(chosen.is_some()) << 6
            | u64::from(attached_to.is_some()) << 7
            | u64::from(has_settled_entry) << 8
            | u64::from(*phased_out) << 9;
        hasher.word(flags);
        hasher.word(
            u64::from(designations.bits()) << 24
                | u64::from(*class_level) << 16
                | u64::from(*chosen_modes) << 8
                | u64::from(*chosen_modes_this_turn),
        );
        hasher.word(u64::from(obj.definition_id.0));
        hasher.word((obj.owner.0 as u64) << 32 | controller.0 as u64);
        std::hash::Hash::hash(&obj.kind(), &mut hasher);
        hasher.word(u64::from(*transforms) << 32 | u64::from(*damage as u32));
        hasher.word(spent_abilities.len() as u64);
        for (kind, count) in counters.iter() {
            std::hash::Hash::hash(&kind, &mut hasher);
            hasher.word(u64::from(count as u32));
        }
        if let Some(target) = attached_to {
            std::hash::Hash::hash(target, &mut hasher);
        }
        if has_settled_entry {
            std::hash::Hash::hash(&settled_entry, &mut hasher);
        }
        Some((PermanentFingerprint(hasher.0), perm.object))
    }

    fn zone_card_key(&self, object: ObjectId, expected: Option<ZoneType>) -> Option<SubjectKey> {
        let zone = self.state.zones.zone_of(object)?;
        if !matches!(zone, ZoneType::Hand | ZoneType::Graveyard | ZoneType::Exile) {
            return None;
        }
        if expected.is_some_and(|want| want != zone) {
            return None;
        }
        let obj = self.state.object(object).ok()?;
        if obj.is_face_down() {
            return None;
        }
        Some(Self::card_key(Some(zone), obj))
    }

    fn sideboard_card_key(&self, object: ObjectId) -> Option<SubjectKey> {
        if self.state.zones.zone_of(object).is_some() || !self.state.zones.is_latest(object) {
            return None;
        }
        let card = self.state.card_id(object)?;
        let owner = self.state.cards[card].owner;
        if !self.state.players[owner.0].sideboard.contains(&card) {
            return None;
        }
        let obj = self.state.entry_object(object);
        if obj.is_face_down() {
            return None;
        }
        Some(Self::card_key(None, obj))
    }

    fn card_key(zone: Option<ZoneType>, obj: &crate::state::game_object::Object) -> SubjectKey {
        let mut hasher = FnvHasher(FnvHasher::OFFSET);
        hasher.word(u64::from(obj.definition_id.0));
        hasher.word(obj.owner.0 as u64);
        std::hash::Hash::hash(&obj.kind(), &mut hasher);
        SubjectKey {
            zone,
            fingerprint: hasher.0,
        }
    }

    fn permanent_key(&self, permanent: PermanentId) -> Option<(SubjectKey, ObjectId)> {
        let (fingerprint, object) = self.permanent_fingerprint(permanent)?;
        Some((
            SubjectKey {
                zone: Some(ZoneType::Battlefield),
                fingerprint: fingerprint.0,
            },
            object,
        ))
    }

    /// Extract the cheap bucket key and object id for a foldable action.
    /// Face-down objects, library/stack candidates, and disallowed decisions
    /// return `None` immediately (never folded).
    fn fold_candidate(
        &self,
        action: &Action,
        allow_select_card: bool,
    ) -> Option<(FoldKey, ObjectId)> {
        let (shell, subject) = decompose_foldable_action(action)?;
        let (bucket, object) = match subject {
            FoldSubject::Permanent(permanent) => self.permanent_key(permanent)?,
            FoldSubject::ZoneCard(object, expected) => {
                (self.zone_card_key(object, expected)?, object)
            }
            FoldSubject::Sideboard(object) => (self.sideboard_card_key(object)?, object),
            FoldSubject::SelectCard(object) if allow_select_card => {
                match self.state.zones.zone_of(object) {
                    Some(ZoneType::Battlefield) => {
                        self.permanent_key(self.state.permanent_of(object)?)?
                    }
                    Some(ZoneType::Hand | ZoneType::Graveyard | ZoneType::Exile) => {
                        (self.zone_card_key(object, None)?, object)
                    }
                    None => (self.sideboard_card_key(object)?, object),
                    Some(ZoneType::Library | ZoneType::Stack | ZoneType::Command) => return None,
                }
            }
            FoldSubject::SelectCard(_) => return None,
        };
        Some(((shell, bucket), object))
    }

    /// Fold actions that differ only in which of several game-indistinguishable
    /// objects they name. The first action of each class in emission order
    /// survives; folded copies are returned as `(surviving_index, object)`
    /// alias pairs.
    ///
    /// Small sets of distinct candidates return without allocating.
    pub(crate) fn fold_action_space(&self, mut space: ActionSpace) -> (ActionSpace, ActionAliases) {
        if space.actions.len() < 2
            || matches!(
                space.kind,
                ActionSpaceKind::DeclareAttacker
                    | ActionSpaceKind::Scry
                    | ActionSpaceKind::Modal
                    | ActionSpaceKind::OrderTriggers
                    | ActionSpaceKind::GameOver
            )
        {
            return (space, None);
        }

        let allow_select_card = self.select_card_decision_allows_fold();

        let mut candidates: SmallVec<[(FoldKey, usize, ObjectId); FOLD_INLINE]> = SmallVec::new();
        let mut needs_grouping = false;
        for (index, action) in space.actions.iter().enumerate() {
            let Some((key, object)) = self.fold_candidate(action, allow_select_card) else {
                continue;
            };
            // Larger sets check for duplicate keys in hash order.
            needs_grouping = needs_grouping
                || candidates.len() == FOLD_INLINE
                || candidates.iter().any(|(earlier, _, _)| *earlier == key);
            candidates.push((key, index, object));
        }
        if !needs_grouping {
            return (space, None);
        }

        let Some(rep_of) = self.find_interchangeable_reps(candidates.len(), None, |i| {
            let (key, _, obj) = candidates[i];
            Some((key, key.1.is_permanent(), obj))
        }) else {
            return (space, None);
        };

        // Candidates are in emission order. Once a representative survives,
        // its candidate slot holds its compacted action index for every alias.
        let mut aliases = Vec::new();
        let mut write = 0;
        let mut next_candidate = 0;
        for read in 0..space.actions.len() {
            if let Some(&(_, index, object)) = candidates.get(next_candidate) {
                if index == read {
                    let ci = next_candidate;
                    next_candidate += 1;
                    if let Some(rep_ci) = rep_of[ci] {
                        aliases.push((candidates[rep_ci].1, object));
                        continue;
                    }
                    candidates[ci].1 = write;
                }
            }
            if write != read {
                space.actions.swap(write, read);
            }
            write += 1;
        }
        space.actions.truncate(write);
        (space, Some(aliases.into_boxed_slice()))
    }

    /// Partition `permanents` into equivalence classes of currently
    /// game-indistinguishable permanents, preserving first-appearance class
    /// order and emission order within each class. Named, face-down, or
    /// layer-timestamped permanents each stay in their own singleton class.
    pub(crate) fn partition_interchangeable_permanents(
        &self,
        permanents: &[PermanentId],
    ) -> Vec<Vec<PermanentId>> {
        if permanents.len() < 2 {
            return permanents.iter().map(|&id| vec![id]).collect();
        }
        let Some(rep_of) =
            self.interchangeable_permanent_reps(permanents.iter().copied().map(Some))
        else {
            return permanents.iter().map(|&id| vec![id]).collect();
        };
        let mut classes: Vec<Vec<PermanentId>> = Vec::with_capacity(permanents.len());
        let mut class_of = vec![0usize; permanents.len()];
        for (i, &perm_id) in permanents.iter().enumerate() {
            if let Some(rep_i) = rep_of[i] {
                classes[class_of[rep_i]].push(perm_id);
            } else {
                class_of[i] = classes.len();
                classes.push(vec![perm_id]);
            }
        }
        classes
    }

    /// Earlier representative of each interchangeable permanent, in input order.
    /// An omitted permanent keeps its own slot and never represents another.
    pub(super) fn interchangeable_permanent_reps(
        &self,
        permanents: impl Iterator<Item = Option<PermanentId>>,
    ) -> Option<Representatives> {
        let buckets: Vec<_> = permanents
            .map(|permanent| permanent.and_then(|id| self.permanent_fingerprint(id)))
            .collect();
        self.find_interchangeable_reps(buckets.len(), None, |i| {
            buckets[i].map(|(fingerprint, obj)| (fingerprint, true, obj))
        })
    }

    /// Keep the first representative of each equivalence class of
    /// game-indistinguishable permanent or graveyard targets in `targets`,
    /// preserving emission order and leaving players and stack targets intact.
    pub(crate) fn deduplicate_interchangeable_targets(
        &self,
        mut targets: Vec<Target>,
    ) -> Vec<Target> {
        if targets.len() < 2 {
            return targets;
        }
        let keys: Vec<Option<(SubjectKey, ObjectId)>> = targets
            .iter()
            .map(|&target| match target {
                Target::Permanent(permanent) => self.permanent_key(permanent),
                Target::GraveyardCard(object) => self
                    .zone_card_key(object, Some(ZoneType::Graveyard))
                    .map(|key| (key, object)),
                Target::Player(_)
                | Target::StackSpell(_)
                | Target::StackAbility(_)
                | Target::ExiledCard(_) => None,
            })
            .collect();
        let Some(rep_of) = self.find_interchangeable_reps(keys.len(), None, |i| {
            keys[i].map(|(key, obj)| (key, key.is_permanent(), obj))
        }) else {
            return targets;
        };
        let mut i = 0;
        targets.retain(|_| {
            let keep = rep_of[i].is_none();
            i += 1;
            keep
        });
        targets
    }

    /// Earlier equivalent representatives for visible object occurrences.
    /// Library positions and the stack have individual rules identities.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn interchangeable_object_reps(
        &self,
        objects: &[ObjectId],
        viewer: PlayerId,
    ) -> Option<Representatives> {
        let keys: Vec<_> = objects
            .iter()
            .map(|&object| {
                if self.state.zones.zone_of(object) == Some(ZoneType::Battlefield) {
                    let (key, _) = self.permanent_key(self.state.permanent_of(object)?)?;
                    Some((key, true, object))
                } else {
                    Some((self.zone_card_key(object, None)?, false, object))
                }
            })
            .collect();
        self.find_interchangeable_reps(keys.len(), Some(viewer), |i| keys[i])
    }

    /// Shared three-stage equivalence pass: cheap key + record grouping,
    /// fail-closed `ReferenceCensus`, then post-census layered permanent
    /// comparison. Returns `None` when no item folds into an earlier
    /// representative.
    fn find_interchangeable_reps<K: Copy + Eq + std::hash::Hash>(
        &self,
        len: usize,
        viewer: Option<PlayerId>,
        item: impl Fn(usize) -> Option<(K, bool, ObjectId)>,
    ) -> Option<Representatives> {
        // Candidate indices in ascending order, partitioned into runs that
        // share a key hash; only items inside one run can share a key.
        let mut order: Vec<(u64, usize)> = Vec::new();
        if len > FOLD_INLINE {
            order.reserve(len);
            order.extend((0..len).filter_map(|i| item(i).map(|(key, _, _)| (hash_of(&key), i))));
            order.sort_unstable();
            if !order.windows(2).any(|w| w[0].0 == w[1].0) {
                return None;
            }
        }

        let mut membership: SmallVec<[(usize, usize); FOLD_INLINE]> =
            smallvec![(usize::MAX, usize::MAX); len];
        let mut watch = WatchList::default();
        let mut has_perm_dup = false;
        let mut next_group = 0usize;

        let mut group_run = |run: &[usize]| {
            for (n, &i) in run.iter().enumerate() {
                if membership[i].0 != usize::MAX {
                    continue;
                }
                let Some((key_i, is_perm, obj_i)) = item(i) else {
                    continue;
                };
                let mut group = usize::MAX;
                for &j in &run[n + 1..] {
                    if membership[j].0 != usize::MAX {
                        continue;
                    }
                    let Some((key_j, _, obj_j)) = item(j) else {
                        continue;
                    };
                    if key_i != key_j || !self.same_object_pair_cheap(is_perm, obj_i, obj_j) {
                        continue;
                    }
                    if group == usize::MAX {
                        group = next_group;
                        next_group += 1;
                        has_perm_dup |= is_perm;
                        membership[i] = (group, watch.slot(obj_i));
                    }
                    membership[j] = (group, watch.slot(obj_j));
                }
            }
        };

        if len > FOLD_INLINE {
            let mut run: Vec<usize> = Vec::new();
            let mut start = 0;
            while start < order.len() {
                let hash = order[start].0;
                let end = start + order[start..].partition_point(|&(h, _)| h == hash);
                if end - start >= 2 {
                    run.clear();
                    run.extend(order[start..end].iter().map(|&(_, i)| i));
                    group_run(&run);
                }
                start = end;
            }
        } else {
            let all: [usize; FOLD_INLINE] = std::array::from_fn(|i| i);
            group_run(&all[..len]);
        }

        if watch.objects.is_empty() {
            return None;
        }

        let census =
            ReferenceCensus::run_with_perm_flag(self, &watch.objects, has_perm_dup, viewer);
        if census.all_named() {
            return None;
        }

        let mut rep_of = smallvec![None; len];
        let mut any_folded = false;
        type PermRep = (usize, PermanentId, Arc<Characteristics>);
        // First permanent representative per cheap group, plus the rare
        // further ones (same cheap group, distinct post-census view).
        let mut first_perm_rep: Vec<Option<PermRep>> = if has_perm_dup {
            vec![None; next_group]
        } else {
            Vec::new()
        };
        let mut extra_perm_reps: Vec<(usize, PermRep)> = Vec::new();
        let mut card_rep: SmallVec<[Option<usize>; FOLD_INLINE]> = smallvec![None; next_group];

        for i in 0..len {
            let (g, slot) = membership[i];
            if g == usize::MAX || census.is_named(slot) {
                continue;
            }
            let Some((_, is_perm, object)) = item(i) else {
                continue;
            };
            if is_perm {
                let Some(perm_id) = self.state.permanent_of(object) else {
                    continue;
                };
                let equivalent = |&(_, rep_perm, ref rep_view): &PermRep| {
                    self.post_census_permanents_equivalent(rep_perm, rep_view, perm_id)
                };
                let matched = first_perm_rep[g]
                    .as_ref()
                    .filter(|rep| equivalent(rep))
                    .or_else(|| {
                        first_perm_rep[g].as_ref()?;
                        extra_perm_reps
                            .iter()
                            .find(|(rep_g, rep)| *rep_g == g && equivalent(rep))
                            .map(|(_, rep)| rep)
                    })
                    .map(|&(rep_idx, _, _)| rep_idx);
                if let Some(rep_idx) = matched {
                    rep_of[i] = Some(rep_idx);
                    any_folded = true;
                } else if let Some(view) = self.foldable_permanent_view(perm_id) {
                    let rep = (i, perm_id, view);
                    if first_perm_rep[g].is_none() {
                        first_perm_rep[g] = Some(rep);
                    } else {
                        extra_perm_reps.push((g, rep));
                    }
                }
            } else if let Some(rep_idx) = card_rep[g] {
                rep_of[i] = Some(rep_idx);
                any_folded = true;
            } else {
                card_rep[g] = Some(i);
            }
        }

        any_folded.then_some(rep_of)
    }
}
