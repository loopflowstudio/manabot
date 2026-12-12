// zones.rs
// Zone management, card movement, and utility methods on Game.

use super::history_reads::PlayerHistoryFact;
use crate::state::permanent::Designation;
use crate::state::stack_object::TargetAnswers;
use std::{collections::VecDeque, sync::Arc};

use crate::state::permission::{PlayCost, PlayDuration, PlayFace, PlayKeyword, PlayTerms};
use crate::{
    agent::action::AgentError,
    cards::content_pack::default_content_pack,
    experience::PresentationRule,
    flow::{
        cast_permission::{FaceDownExile, FaceDownViewer},
        decision::{Decision, EffectFrame, FrameCompletion},
        event::GameEvent,
        game::{CastChoices, Game},
        identity::{DepartedObject, LatestAppearance, Transition},
        proposed_event::{
            EntryFace, EventBatch, EventBinding, EventResult, LibraryDeparture, PendingEvent,
            ProposedEvent, ReplacementId, ZoneEntry,
        },
        statics::{Asker, LayerBoard},
        trigger::{DelayedTrigger, DelayedTriggerEvent},
    },
    state::{
        ability::{
            CastFrom, CastWindow, DayNight, Effect, LibraryEnd, ObjectSelector, PaymentCost,
        },
        card::{
            CardDefId, Keyword, PrintedCharacteristics, ReplacementEffect, StaticAbility,
            TransformAction,
        },
        effect::{Affected, ContinuousEffect, CopyException, EffectDuration, Modification},
        game_object::{
            AbilitySource, CardId, Object, ObjectId, PermanentId, PermanentLki, PlayerId, PublicId,
            Target, TransformingFaces,
        },
        mana::ManaCost,
        payment::{How, Toward},
        permanent::CounterKind,
        permanent::ValueChoice,
        permanent::{Permanent, SpellEntry},
        predicate::{CardPredicate, GraveyardArrival},
        stack_object::{CopiableSpell, Departed, SpellLki, SpellOnStack, StackObject},
        zone::ZoneType,
    },
};

/// What makes a permanent transform (CR 701.27). Daybound and nightbound
/// permanents transform only with day and night (CR 702.145).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformCause {
    /// A spell, ability or test instruction: "transform this".
    Instruction,
    /// Day becoming night or night becoming day.
    DayNight,
}

impl ZoneEntry {
    pub(super) fn permanent(
        self,
        id: PublicId,
        object_id: ObjectId,
        object: &Object,
        controller: PlayerId,
        entry_turn: u32,
        without_continuous_control: bool,
    ) -> Permanent {
        let mut permanent = Permanent::new(id, object_id, object);
        permanent.chosen = self.chosen;
        permanent.entered_face_down = self.face == EntryFace::FaceDown;
        permanent.controller = controller;
        permanent.entry_turn = entry_turn;
        permanent.without_continuous_control = without_continuous_control;
        permanent.spell_entry = self.spell;
        permanent.tapped = self.tapped;
        permanent.counters = self.counters;
        permanent.attached_to = self.attached_to;
        permanent
    }

    fn show_battlefield_face(&self, object: &mut Object) {
        match self.face {
            EntryFace::ModalBack | EntryFace::Transformed if !object.is_transformed() => {
                show_back_face(object);
            }
            // A face-down spell's profile has already turned it face down.
            EntryFace::FaceDown if !object.is_face_down() => {
                object.turn_face_down(PrintedCharacteristics::face_down().clone());
            }
            EntryFace::Melded { result, .. } if !self.entry_copy => {
                let row = default_content_pack()
                    .definition(result)
                    .expect("meld result");
                object.show_melded(result, row.printed.clone());
            }
            _ => {}
        }
    }

    pub(super) fn prospective_object(
        &self,
        game: &Game,
        id: ObjectId,
        from: Option<ZoneType>,
    ) -> Option<Object> {
        game.battlefield_entry_face(id, self)?;
        let mut object = game.state.entry_object(id).clone();
        object.mint_appearance(from, ZoneType::Battlefield, self.entry_copy);
        self.show_profile(&mut object);
        self.show_battlefield_face(&mut object);
        (!object.types.is_instant_or_sorcery()).then_some(object)
    }

    fn show_profile(&self, object: &mut Object) {
        match self.profile {
            crate::state::card::SpellProfile::BackFace => show_back_face(object),
            profile => object.show_inset(profile),
        }
    }
}

fn show_back_face(object: &mut Object) {
    let faces = default_content_pack()
        .transforming_faces(object)
        .expect("offered back face");
    debug_assert!(!faces.back_up);
    object.show_transforming_face(faces.turned_over());
}

impl Game {
    pub(crate) fn set_known_hand_count(
        &mut self,
        player: PlayerId,
        definition: CardDefId,
        count: u32,
    ) {
        let known = self.state.known_hand_mut(player);
        if count == 0 {
            known.remove(&definition);
        } else {
            known.insert(definition, count);
        }
    }

    /// Retain only independent minima after a hand departure. A definition
    /// is supplied only when the opponent can identify the departing card.
    pub(crate) fn forget_hand_card(&mut self, player: PlayerId, definition: Option<CardDefId>) {
        if self.state.players[player.0].known_hand.is_empty() {
            return;
        }
        self.remember_decklist(player, &[]);
        let known = self.state.known_hand_mut(player);
        if let Some(definition) = definition {
            if let Some(count) = known.get_mut(&definition) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    known.remove(&definition);
                }
            }
        } else {
            known.retain(|_, count| {
                *count = count.saturating_sub(1);
                *count > 0
            });
        }
    }

    /// Tapped creatures the opponent of `player` controls.
    pub(crate) fn tapped_opponent_creatures(&self, player: PlayerId) -> Vec<PermanentId> {
        self.iter_battlefield_permanents(PlayerId(1 - player.0))
            .filter(|id| {
                self.permanent_is_battlefield_creature(*id)
                    && self.state.permanents[*id]
                        .as_ref()
                        .is_some_and(|permanent| permanent.tapped)
            })
            .collect()
    }

    /// The next placement of `remaining` counters, if any remain and a
    /// tapped opposing creature can receive one.
    pub(crate) fn distribute_counters(
        &self,
        player: PlayerId,
        kind: CounterKind,
        remaining: usize,
    ) -> Option<Decision> {
        (remaining > 0 && !self.tapped_opponent_creatures(player).is_empty()).then_some(
            Decision::DistributeCounters {
                player,
                kind,
                remaining,
            },
        )
    }

    /// A melded permanent sums the two front faces (CR 202.3c). A token
    /// copying the result has no constituent cards and keeps mana value zero.
    pub(super) fn meld_mana_value(&self, first: CardId, second: CardId) -> u8 {
        [first, second]
            .into_iter()
            .filter_map(|card| default_content_pack().definition(self.state.cards[card].definition))
            .filter_map(|definition| definition.mana_cost.as_ref())
            .map(|cost| cost.mana_value)
            .sum()
    }

    pub(super) fn meld_partners<'a>(
        &'a self,
        player: PlayerId,
        source: ObjectId,
        name: &'a str,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        let owns_source = self
            .lookup_current_permanent(source)
            .ok()
            .is_some_and(|id| {
                self.state[source].owner == player
                    && self.state.permanents[id].as_ref().unwrap().controller == player
            });
        self.iter_battlefield_permanents(player)
            .filter(move |id| {
                owns_source
                    && self.permanent_is_battlefield_creature(*id)
                    && self.characteristics(*id).name == name
            })
            .filter_map(|id| self.permanent_object(id))
            .filter(move |object| *object != source && self.state[*object].owner == player)
    }

    /// Permanents `player` controls that a cost taking them `how` (sacrificed,
    /// returned or tapped) may pick.
    pub(crate) fn cost_candidates<'a>(
        &'a self,
        player: PlayerId,
        how: How,
        predicate: &'a CardPredicate,
        asker: Asker<'a>,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        self.iter_battlefield_permanents(player)
            .filter(move |&id| self.permanent_matches_predicate(id, predicate, asker))
            .filter(move |&id| how != How::Sacrificed || self.can_be_sacrificed(id))
    }

    /// Zone inspection never reveals a library's order. All consumers use
    /// this stable order for private selection candidates and visible cards.
    pub(crate) fn selection_zone_objects(&self, owner: PlayerId, zone: ZoneType) -> Vec<ObjectId> {
        let mut objects = self.state.zones.zone_objects(zone, owner).to_vec();
        objects.sort_unstable_by_key(|object| (self.state[*object].definition_id, *object));
        objects
    }

    pub(crate) fn selection_zone_cards(&self, owner: PlayerId, zone: ZoneType) -> Vec<CardId> {
        self.selection_zone_objects(owner, zone)
            .into_iter()
            .filter_map(|object| self.state.card_of(object))
            .collect()
    }

    /// Whether `object` is the top card of its owner's library, so moving it
    /// shifts every remembered library position up by one.
    pub(super) fn is_library_top(&self, object: ObjectId) -> bool {
        self.state
            .zones
            .top(ZoneType::Library, self.state[object].owner)
            == Some(object)
    }

    pub(crate) fn shuffle_library(&mut self, player: PlayerId) {
        self.shuffle_library_excluding(player, &[]);
    }

    /// Shuffle `player`'s library except `excluded`, which keep their ranks
    /// and appearances for the instruction to place (CR 701.24b).
    pub(super) fn shuffle_library_excluding(&mut self, player: PlayerId, excluded: &[ObjectId]) {
        self.forget_library_order(player);
        self.state.library_order_pins_mut(player).clear();
        // CR 701.20d. Retire every shuffled appearance even if its physical
        // card comes back to the same rank. The surrounding instruction owns
        // publication of the resulting top, including during announcements.
        let mut shuffled = Vec::new();
        if let Some(state) = self.state.library_top_exposures_mut().as_mut() {
            let seat = &mut state[player.0];
            for set in [&mut seat.revealed, &mut seat.instruction] {
                set.retain(|object| {
                    let kept = excluded.contains(object);
                    if !kept {
                        shuffled.push(*object);
                    }
                    kept
                });
            }
        }
        for object in shuffled {
            // Sampling can deal a previously seen physical card to another
            // hidden zone without making a rules move.
            if self.state.zones.zone_of(object) == Some(ZoneType::Library) {
                let appearance = self.latest_appearance(object).expect("library object");
                let _ = self.renew_library_appearance(player, appearance);
            }
        }
        self.state.shuffle_library_excluding(player, excluded);
        self.assert_library_knowledge();
    }

    /// Renew a revealed card that stays in its library (CR 701.20d). Card
    /// capture follows appearances, so it records the new one too.
    pub(super) fn renew_library_appearance(
        &mut self,
        owner: PlayerId,
        appearance: LatestAppearance,
    ) -> Transition {
        let renewed = self.state.renew_library_appearance(owner, appearance);
        let library = Some(ZoneType::Library);
        self.capture_object_move(renewed.arrival.id(), library, library, owner);
        renewed
    }

    /// A rules placement retires a revealed object when its rank changes.
    /// Sampling writes its hypothetical placements directly to the zones.
    pub(super) fn place_in_library(
        &mut self,
        owner: PlayerId,
        appearance: LatestAppearance,
        index: usize,
    ) -> LatestAppearance {
        let object = appearance.id();
        let library = self.state.zones.zone_objects(ZoneType::Library, owner);
        let index = index.min(library.len() - 1);
        if library[index] == object {
            return appearance;
        }
        self.state.reposition_library(owner, object, index);
        if self.was_revealed_in_library(owner, object) {
            self.renew_library_appearance(owner, appearance).arrival
        } else {
            appearance
        }
    }

    /// Reveal before moving; public hand knowledge retains definition counts,
    /// never the identity of the physical copy. `entry` says whether the
    /// card's library position was public as it left.
    #[must_use]
    pub(crate) fn reveal_object_to_hand(
        &mut self,
        appearance: LatestAppearance,
        player: PlayerId,
        entry: ZoneEntry,
    ) -> Option<Transition> {
        let object = appearance.id();
        if !self.state.zones.is_latest(object) {
            return None;
        }
        let definition = self.state.entry_object(object).definition_id;
        self.remember_decklist(player, &[object]);
        self.emit(GameEvent::CardRevealed {
            owner: player,
            definition,
        });
        let before = self.state.players[player.0]
            .known_hand
            .get(&definition)
            .copied()
            .unwrap_or(0);
        let moved = self.move_object_with_entry(appearance, ZoneType::Hand, entry)?;
        if self
            .state
            .zones
            .contains(moved.arrival.id(), ZoneType::Hand, player)
        {
            self.set_known_hand_count(player, definition, before + 1);
        }
        Some(moved)
    }

    /// `player` reveals their hand: every card in it becomes public
    /// definition knowledge, as with a card revealed into hand.
    pub(crate) fn reveal_hand(&mut self, player: PlayerId) {
        for object in self
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .to_vec()
        {
            self.emit(GameEvent::CardRevealed {
                owner: player,
                definition: self.state[object].definition_id,
            });
        }
        self.remember_hand(player);
    }

    /// Reveal chosen hand cards and retain their public definition minima.
    pub(crate) fn reveal_hand_cards(&mut self, player: PlayerId, objects: &[ObjectId]) {
        let mut counts = std::collections::BTreeMap::new();
        for &object in objects {
            let definition = self.state[object].definition_id;
            *counts.entry(definition).or_insert(0_u32) += 1;
            self.emit(GameEvent::CardRevealed {
                owner: player,
                definition,
            });
        }
        let known = self.state.known_hand_mut(player);
        for (definition, count) in counts {
            let minimum = known.entry(definition).or_default();
            *minimum = (*minimum).max(count);
        }
        self.remember_decklist(player, objects);
    }

    /// In a two-player game, inspecting the opponent's hand establishes the
    /// same definition minima as revealing it, without a reveal event.
    pub(crate) fn remember_hand(&mut self, player: PlayerId) {
        let mut counts = std::collections::BTreeMap::new();
        for object in self.state.zones.zone_objects(ZoneType::Hand, player).iter() {
            *counts
                .entry(self.state[*object].definition_id)
                .or_insert(0_u32) += 1;
        }
        for (definition, count) in counts {
            self.set_known_hand_count(player, definition, count);
        }
        self.remember_decklist(player, &[]);
    }

    /// The permanents `player` controls, in battlefield order.
    pub(crate) fn battlefield_permanents(&self, player: PlayerId) -> Vec<PermanentId> {
        self.iter_battlefield_permanents(player).collect()
    }

    /// Borrowed traversal for readers; mutation paths use the owned snapshot.
    /// Phased-out permanents are treated as though they don't exist
    /// (CR 702.26b), so every rules reader skips them here.
    pub(crate) fn iter_battlefield_permanents(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = PermanentId> + '_ {
        self.iter_battlefield_including_phased_out(player)
            .filter(|&id| !self.is_phased_out(id))
    }

    /// Every permanent in `player`'s battlefield zone, phased out or not:
    /// the observation's rows, which show phased-out permanents with their
    /// record (they are public, CR 702.26b).
    pub(crate) fn iter_battlefield_including_phased_out(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = PermanentId> + '_ {
        self.state
            .zones
            .battlefield_objects(player)
            .iter()
            .filter_map(|object| self.state.permanent_of(*object))
    }

    /// The untap step (CR 502.3), less permanents a static effect keeps
    /// from untapping during it. They untap simultaneously, so every
    /// exemption is read from the board as the step begins.
    pub(crate) fn untap_all_permanents(&mut self, player: PlayerId) {
        let untapping: Vec<PermanentId> = self
            .iter_battlefield_permanents(player)
            .filter(|&id| !self.doesnt_untap(id))
            .collect();
        for permanent_id in untapping {
            self.untap_permanent(permanent_id);
        }
    }

    /// CR 502.3: ask `player` about the next tapped permanent that they may
    /// choose not to untap. Choosing to untap does it at once; choosing not
    /// to leaves a record that it doesn't untap this step. A permanent that
    /// can't untap, or whose stun counter would be removed instead, asks
    /// nothing.
    pub(crate) fn ask_next_may_not_untap(
        &mut self,
        player: PlayerId,
    ) -> Option<crate::agent::action::ActionSpace> {
        use crate::flow::decision::{Decision, EffectFrame, FrameCompletion, SuspendedResolution};
        use crate::state::ability::{Effect, ObjectSelector};
        use crate::state::card::Restriction;
        use crate::state::effect::{EffectDuration, Modification};
        if !self.may_have_board_feature(super::statics::BoardFeature::MayNotUntap) {
            return None;
        }
        let asked = self
            .layer_views(self.iter_battlefield_permanents(player))
            .filter(|(id, view)| {
                view.static_abilities.contains(&StaticAbility::MayNotUntap)
                    && self.state.permanents[*id]
                        .as_ref()
                        .is_some_and(|permanent| {
                            permanent.tapped && permanent.counter_count(CounterKind::Stun) == 0
                        })
                    && !self.doesnt_untap(*id)
                    && !self.cant_become_untapped(*id)
            })
            .find_map(|(id, _)| self.permanent_object(id))?;
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.completion = FrameCompletion::Continue;
        frame.bind_source(Some(asked), Some(asked));
        let this = || ObjectSelector::This;
        *self.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame,
            decision: Decision::ChooseOption {
                player,
                options: vec![
                    vec![Effect::ApplyContinuous {
                        affected: this(),
                        modification: Modification::Restriction(Restriction::DoesntUntap),
                        duration: EffectDuration::YourNextUntapStep,
                    }],
                    vec![Effect::Untap { what: this() }],
                ],
            },
        });
        self.suspended_decision_action_space()
    }

    /// Untap the other players' permanents that untap during each other
    /// player's untap step (Bender's Waterskin), unless they've lost that
    /// ability.
    pub(crate) fn untap_during_other_untap_steps(&mut self, active: PlayerId) {
        let other = PlayerId(1 - active.0);
        let untapping: Vec<PermanentId> = self
            .layer_views(self.iter_battlefield_permanents(other))
            .filter(|(_, view)| {
                view.static_abilities
                    .contains(&StaticAbility::UntapsDuringOtherUntapSteps)
            })
            .map(|(id, _)| id)
            .collect();
        for permanent_id in untapping {
            self.untap_permanent(permanent_id);
        }
    }

    pub(crate) fn mark_permanents_not_summoning_sick(&mut self, player: PlayerId) {
        for permanent_id in self.battlefield_permanents(player) {
            self.state.clear_summoning_sickness(permanent_id);
        }
    }

    #[must_use]
    pub(super) fn put_library_top_in_hand(
        &mut self,
        appearance: LatestAppearance,
    ) -> Option<Transition> {
        self.move_object_with_entry(
            appearance,
            ZoneType::Hand,
            ZoneEntry {
                library_departure: LibraryDeparture::Top,
                ..Default::default()
            },
        )
    }

    /// Cards currently in the seat's hand (the layer board's hand dependency).
    pub(super) fn hand_size(&self, player: PlayerId) -> i32 {
        self.state.zones.size(ZoneType::Hand, player) as i32
    }

    /// Draw `amount` cards outside a resolving instruction, running each
    /// replacement's instructions as its own frame.
    pub fn draw_cards(&mut self, player: PlayerId, amount: usize) {
        self.run_draws(player, amount, false);
    }

    /// Draw `amount` cards one at a time (CR 121.2) as a frame of its own:
    /// the turn-based draw (CR 504.1) and draws outside a resolution.
    pub(super) fn run_draws(&mut self, player: PlayerId, amount: usize, draw_step: bool) {
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.batch = Some(self.draw_instruction(&frame, [(player, amount)], draw_step));
        frame.completion = FrameCompletion::Continue;
        self.run_frame(frame);
    }

    /// CR 702.94a: as `player` draws `card`, the first card they've drawn
    /// this turn, each miracle it has lets them reveal it. The reveal's linked
    /// trigger then offers the cast at that miracle's cost. The returned frame
    /// asks before any further draw.
    pub(crate) fn miracle_reveals(&self, player: PlayerId, card: ObjectId) -> Option<EffectFrame> {
        if !self.with_layer_board(|board| board.static_kinds.cards_in_hand_have_miracle) {
            return None;
        }
        let mut reveals = Vec::new();
        self.for_each_functioning_static(Some(player), |source, ability| {
            if let StaticAbility::CardsInHandHaveMiracle { predicate, cost } = ability {
                if self.object_matches_predicate(card, predicate, Asker::Source(source.object)) {
                    let cast = CastWindow {
                        cost: PlayCost::Miracle(cost.clone()),
                        ..CastWindow::new(CastFrom::Objects(ObjectSelector::This))
                    };
                    reveals.push(Effect::OptionalPayment {
                        cost: Box::new(PaymentCost::Mana(ManaCost::default())),
                        if_paid: vec![
                            Effect::Reveal {
                                what: ObjectSelector::This,
                            },
                            Effect::WhenYouDo {
                                x: None,
                                program: vec![Effect::MayCast(Box::new(cast))].into(),
                            },
                        ],
                        if_declined: Vec::new(),
                    });
                }
            }
        });
        if reveals.is_empty() {
            return None;
        }
        let mut frame = EffectFrame::new(player, reveals);
        frame.source_identity = Some(AbilitySource::exact(card));
        Some(frame)
    }

    /// CR 101.2, 121.3: whether `player` can draw at all.
    pub(crate) fn can_draw_cards(&self, player: PlayerId) -> bool {
        !self.player_has(player, &Modification::CantDraw)
    }

    /// An instruction for each player to draw some number of cards, replaced
    /// as a whole before its first draw is proposed (CR 121.2a).
    pub(super) fn draw_instruction(
        &self,
        frame: &EffectFrame,
        instruction: impl IntoIterator<Item = (PlayerId, usize)>,
        draw_step: bool,
    ) -> EventBatch {
        let already = frame.applied_replacements.as_deref().map_or(&[][..], |a| a);
        let (owed, applied) = self.instructed_draws(instruction, already);
        let start = self.cards_drawn_by_seat();
        self.draw_batch(frame, owed, start, applied, draw_step)
    }

    /// The next of `owed` draws, one proposal per batch so each draw sees the
    /// replacements that apply to it (CR 121.2, 616.1). The draws a
    /// replacement's instructions make start with that event's `applied`
    /// replacements, which cannot apply to them again (CR 614.5). Counting
    /// starts from each seat's draws this turn when the instruction began.
    pub(crate) fn draw_batch(
        &self,
        frame: &EffectFrame,
        mut owed: VecDeque<(PlayerId, usize)>,
        start: [u32; 2],
        applied: Vec<(PlayerId, ReplacementId)>,
        draw_step: bool,
    ) -> EventBatch {
        let next = loop {
            let Some((player, count)) = owed.pop_front() else {
                break None;
            };
            // CR 121.3, 614.17c: a prohibited draw is never proposed, so it
            // can't be replaced or lose the game from an empty library.
            if count == 0 || !self.can_draw_cards(player) {
                continue;
            }
            if count > 1 {
                owed.push_front((player, count - 1));
            }
            break Some(ProposedEvent::Draw { player, draw_step });
        };
        let instructed: Vec<_> = applied
            .iter()
            .filter(|(drawer, _)| {
                matches!(&next, Some(ProposedEvent::Draw { player, .. }) if player == drawer)
            })
            .map(|(_, identity)| *identity)
            .collect();
        let binding = EventBinding::Draw {
            owed,
            start,
            applied,
        };
        let mut batch = self.event_with_inherited_replacements(frame, binding, next);
        if let Some(event) = batch.events.first_mut() {
            event.applied.extend(instructed);
        }
        batch
    }

    /// Each seat's cards drawn this turn, where a draw instruction starts
    /// counting the cards it draws.
    pub(crate) fn cards_drawn_by_seat(&self) -> [u32; 2] {
        let history = &self.state.turn.history;
        [history[0].cards_drawn, history[1].cards_drawn]
    }

    /// Put the top card of `player`'s library into their hand: one draw
    /// after its replacements (CR 121.1). From an empty library it draws
    /// nothing and the player loses at the next state-based check (CR 121.4,
    /// 704.5b).
    #[must_use]
    pub(super) fn commit_draw(&mut self, player: PlayerId, draw_step: bool) -> Option<Transition> {
        self.refresh_visible_cards();
        let Some(object) = self.state.zones.top(ZoneType::Library, player) else {
            self.state.set_drew_when_empty(player, true);
            return None;
        };
        let appearance = self.latest_appearance(object)?;
        if self.card_capture.is_some() || self.statistics.is_some() {
            self.capture_drawing = Some(object);
        }
        let drawn = self.put_library_top_in_hand(appearance);
        self.capture_drawing = None;
        let drawn = drawn?;
        let nth_this_turn = self.state.record_draw(player);
        if self
            .history_reads()
            .reads(super::history_reads::HistoryReads::DRAWN)
        {
            self.state.record_drawn_card(drawn.arrival.id());
        }
        self.emit(GameEvent::CardDrawn {
            player,
            nth_this_turn,
        });
        self.presentation_drawn(player, drawn.arrival.id(), draw_step);
        self.refresh_visible_cards();
        Some(drawn)
    }

    /// Tap a permanent, emitting a `PermanentTapped` event on the
    /// untapped-to-tapped transition (CR 603.10-style "becomes tapped").
    /// Returns whether the permanent transitioned. Tapping for mana triggers
    /// nothing here: triggered mana abilities wait for the mana ability to
    /// produce mana (CR 106.12a; `flow/mana.rs`).
    pub(crate) fn tap_permanent(&mut self, permanent_id: PermanentId, for_mana: bool) -> bool {
        self.break_simultaneous_batch();
        self.tap_in_batch(permanent_id, for_mana)
    }

    /// Tap a permanent as part of the open simultaneous batch: a declaration or
    /// one multi-permanent instruction taps everything at once (CR 603.2c).
    pub(crate) fn tap_in_batch(&mut self, permanent_id: PermanentId, for_mana: bool) -> bool {
        let first_this_turn = !self.state.tapped_this_turn(permanent_id);
        if !self.state.tap(permanent_id) {
            return false;
        }
        self.emit(GameEvent::PermanentTapped {
            permanent: permanent_id,
            for_mana,
            toward: None,
            first_this_turn,
        });
        true
    }

    /// Untap a permanent, emitting `PermanentUntapped` on the tapped-to-
    /// untapped transition ("becomes untapped"); a stun counter removed
    /// instead (CR 122.1d) or an untapped permanent emits nothing. Every
    /// untap, the untap step's included, comes through here. Returns whether
    /// the permanent transitioned.
    pub(crate) fn untap_permanent(&mut self, permanent_id: PermanentId) -> bool {
        // CR 101.2: a permanent that can't become untapped never "would
        // become untapped", so a stun counter on it stays (CR 122.1d). The
        // untap step and "untap during each other untap step" both land here.
        if self.cant_become_untapped(permanent_id) {
            return false;
        }
        let untapped = self.state.untap(permanent_id);
        if untapped {
            if let Some(object) = self.permanent_object(permanent_id) {
                // CR 611.2b: "for as long as [this] remains tapped".
                self.end_effects(|effect| {
                    effect.duration == EffectDuration::WhileSourceTapped
                        && effect.source_object == Some(object)
                });
            }
            self.emit(GameEvent::PermanentUntapped {
                permanent: permanent_id,
            });
        }
        untapped
    }

    /// Create a token from the token definition keyed `key` (`token.<name>`)
    /// under `controller`'s control. A token is an `ObjectKind::Token` object in
    /// `GameState::objects`, never a card; state-based actions remove it once it
    /// leaves the battlefield (CR 704.5d).
    /// Returns the token's permanent, absent if it did not stay on the battlefield.
    pub fn create_token(&mut self, key: &str, controller: PlayerId) -> Option<PermanentId> {
        self.create_token_with_entry(key, controller, ZoneEntry::default())
    }

    pub fn create_token_attacking(
        &mut self,
        key: &str,
        controller: PlayerId,
        target: crate::flow::combat::AttackTarget,
    ) -> Option<PermanentId> {
        self.create_token_with_entry(
            key,
            controller,
            ZoneEntry {
                tapped: true,
                attack_target: Some(target),
                ..Default::default()
            },
        )
    }

    /// Create an Aura token already attached to `host` (CR 303.7), absent if
    /// it can't legally enchant it.
    pub fn create_token_attached(
        &mut self,
        key: &str,
        controller: PlayerId,
        host: PermanentId,
    ) -> Option<PermanentId> {
        let attached_to = self
            .permanent_object(host)
            .map(crate::state::game_object::AttachmentTarget::Permanent)?;
        self.create_token_with_entry(
            key,
            controller,
            ZoneEntry {
                attached_to: Some(attached_to),
                ..Default::default()
            },
        )
    }

    /// Create a token blocking the attacker if the entry can legally block it.
    pub fn create_token_blocking(
        &mut self,
        key: &str,
        controller: PlayerId,
        attacker: PermanentId,
    ) -> Option<PermanentId> {
        let blocked_attacker = self.permanent_object(attacker);
        self.create_token_with_entry(
            key,
            controller,
            ZoneEntry {
                blocked_attacker,
                ..Default::default()
            },
        )
    }

    fn create_token_with_entry(
        &mut self,
        key: &str,
        controller: PlayerId,
        entry: ZoneEntry,
    ) -> Option<PermanentId> {
        let batch = self.event_batch(
            EventBinding::None,
            [ProposedEvent::CreateTokens {
                definition: Box::new(crate::flow::proposed_event::TokenSource::Registered {
                    key: key.into(),
                    base_pt: None,
                }),
                controller,
                count: 1,
                added: None,
                entry,
            }],
        );
        self.complete_immediate_batch(batch)
            .iter()
            .flat_map(|result| result.arrivals())
            .find_map(|object| self.lookup_current_permanent(object).ok())
    }

    pub(crate) fn create_emblem(&mut self, key: &str, controller: PlayerId) -> ObjectId {
        let id = self.state.id_gen_mut().next_id();
        let emblem = default_content_pack()
            .instantiate_emblem(key, controller, id)
            .expect("registered emblem");
        let object = self.add_object(emblem);
        self.state
            .place_object(object, controller, ZoneType::Command);
        self.capture_object_move(object, None, Some(ZoneType::Command), controller);
        object
    }

    /// CR 114.4. Only emblems in the command zone contribute these abilities.
    pub(crate) fn emblems(&self) -> impl Iterator<Item = (PlayerId, ObjectId)> + '_ {
        self.functioning_command_objects(None)
    }

    pub(crate) fn prepare_token(
        &mut self,
        key: &str,
        controller: PlayerId,
        base_pt: Option<(i32, i32)>,
    ) -> Option<ObjectId> {
        let public_id = self.state.id_gen_mut().next_id();
        let Some(mut object) = default_content_pack().instantiate_token(key, controller, public_id)
        else {
            debug_assert!(false, "{key:?} is not a key in the token catalog");
            return None;
        };
        if let Some((power, toughness)) = base_pt {
            object.define_base_pt(power, toughness);
        }

        Some(self.add_object(object))
    }

    /// Create a token that's a copy of `source` under `controller` (CR 707.2,
    /// 111.1). A card's definition is its copiable values: play never
    /// mutates it, and counters, damage, tapped state and non-copy effects
    /// live on the `Permanent` and in effect records. The caller supplies
    /// the copiable source values; this allocator never looks up a departed
    /// appearance through its storage slot. `exceptions` become part of the
    /// token's copiable values after the source's own (CR 707.9b); the
    /// token's `CopyEffect` records both and the definition at the root.
    pub(crate) fn prepare_token_copy(
        &mut self,
        values: &crate::state::game_object::CopiableValues,
        controller: PlayerId,
        exceptions: &[CopyException],
    ) -> ObjectId {
        let id = self.state.id_gen_mut().next_id();
        let copy = Object::token_with_copiable_values(id, controller, values, exceptions);
        self.add_object(copy)
    }

    /// Allocate a newly created token or spell copy outside every zone.
    /// All companion stores grow here, in the same creation order.
    pub(super) fn add_object(&mut self, object: Object) -> ObjectId {
        if self.state.disclosure.is_open() {
            let (definition, printed) = object.retained_definition();
            use super::history_reads::HistoryReads;
            let reads = if definition == CardDefId::ANONYMOUS {
                HistoryReads::program(printed)
            } else {
                HistoryReads::definition(definition)
            };
            let previous = self.pool_history_reads;
            self.pool_history_reads.include(reads);
            if previous != self.pool_history_reads {
                // Layer finalization consults the pool for granted abilities' history reads.
                self.state.invalidate_all();
            }
            self.pool_morph_or_suspend |= printed.may_morph_or_suspend();
        }
        self.state.allocate_unzoned_object(object)
    }

    /// A spell copy starts in its creation zone at incarnation zero. Capture its
    /// creation without emitting a rules zone-change event.
    pub(crate) fn create_spell_copy(
        &mut self,
        source: Object,
        id: PublicId,
        controller: PlayerId,
        zone: ZoneType,
    ) -> ObjectId {
        let copy = Object::spell_copy(source, id, controller);
        let object = self.add_object(copy);
        self.state.place_object(object, controller, zone);
        self.capture_object_move(object, None, Some(zone), controller);
        object
    }

    pub(super) fn prepared_copy(&self, source: ObjectId) -> Option<ObjectId> {
        self.state
            .cast_permissions
            .grants
            .iter()
            .find(|grant| {
                grant.is_keyword(PlayKeyword::Prepared)
                    && grant.source == Some(source)
                    && self.state.zones.zone_of(grant.object) == Some(ZoneType::Exile)
            })
            .map(|grant| grant.object)
    }

    fn permanent_of_object(&self, source: ObjectId) -> Option<&crate::state::permanent::Permanent> {
        self.state
            .permanent_of(source)
            .and_then(|id| self.state.permanents[id].as_ref())
    }

    pub fn is_prepared(&self, source: ObjectId) -> bool {
        self.permanent_of_object(source)
            .is_some_and(|permanent| permanent.has_designation(Designation::Prepared))
    }

    pub(super) fn is_harnessed(&self, source: ObjectId) -> bool {
        self.permanent_of_object(source)
            .is_some_and(|permanent| permanent.has_designation(Designation::Harnessed))
    }

    /// CR 717.2d: a Class's level; a Class with no level set is level 1.
    pub fn class_level(&self, source: ObjectId) -> u8 {
        self.permanent_of_object(source)
            .map_or(1, |permanent| permanent.class_level())
    }

    /// CR 717.2a: set a Class to `level` if it is currently lower.
    pub(super) fn set_class_level(&mut self, id: PermanentId, level: u8) {
        if self.live_permanent(id).class_level() >= level {
            return;
        }
        self.state.edit_permanent(id, |p| p.set_class_level(level));
        self.emit(GameEvent::ClassLevelGained {
            permanent: id,
            level,
        });
    }

    /// CR 701.64a: harnessing an already harnessed permanent does nothing.
    pub(crate) fn harness(&mut self, id: PermanentId) {
        if self
            .live_permanent(id)
            .has_designation(Designation::Harnessed)
        {
            return;
        }
        self.state
            .edit_permanent(id, |p| p.set_designation(Designation::Harnessed, true));
    }

    /// CR 701.60a, 701.60c: a suspected permanent has menace and can't block,
    /// both as Layer 6 effects from when it became suspected. Suspecting one
    /// already suspected does nothing (CR 701.60b).
    pub(super) fn suspect(&mut self, id: PermanentId) {
        let permanent = self.live_permanent(id);
        if permanent.has_designation(Designation::Suspected) {
            return;
        }
        let (source, controller) = (permanent.object, permanent.controller);
        self.state
            .edit_permanent(id, |p| p.set_designation(Designation::Suspected, true));
        let timestamp = self.state.id_gen_mut().next_timestamp();
        let record = |modification| ContinuousEffect {
            timestamp,
            source: None,
            controller,
            affected: Affected::Object(source),
            modification,
            duration: EffectDuration::Indefinite,
            source_object: None,
        };
        self.push_effects([
            record(Modification::AddKeywords(crate::state::card::Keywords::of(
                &[Keyword::Menace],
            ))),
            record(Modification::GrantStatic(Box::new(
                StaticAbility::restriction(
                    crate::state::card::StaticScope::This,
                    crate::state::card::Restriction::CantBlock,
                ),
            ))),
        ]);
    }

    pub(super) fn remove_prepared_copy(&mut self, source: ObjectId) {
        if let Some(copy) = self
            .prepared_copy(source)
            .and_then(|copy| self.latest_appearance(copy))
        {
            let owner = self.state[copy.id()].owner;
            self.cease_object(copy, Some(ZoneType::Exile), owner);
        }
        self.state.cast_permissions_mut().grants.retain(|grant| {
            !(grant.is_keyword(PlayKeyword::Prepared) && grant.source == Some(source))
        });
    }

    pub(super) fn unprepare(&mut self, source: ObjectId) {
        if let Some(id) = self.state.permanent_of(source) {
            if self
                .live_permanent(id)
                .has_designation(Designation::Prepared)
            {
                self.state
                    .edit_permanent(id, |p| p.set_designation(Designation::Prepared, false));
            }
        }
        self.remove_prepared_copy(source);
    }

    pub(super) fn prepare(&mut self, id: PermanentId) {
        use crate::state::card::InsetSpell;
        let permanent = self.live_permanent(id);
        let source = permanent.object;
        if self.is_prepared(source)
            || !matches!(
                self.copiable_printed(source).inset,
                Some(InsetSpell::Prepared(_))
            )
        {
            return;
        }
        self.state
            .edit_permanent(id, |p| p.set_designation(Designation::Prepared, true));
        self.create_prepared_copy(source);
    }

    pub(super) fn create_prepared_copy(&mut self, source: ObjectId) {
        use crate::{flow::cast_permission::PlayGrant, state::card::InsetSpell};
        let face = self.copiable_object(source);
        let Some(InsetSpell::Prepared(program)) = &face.inset else {
            return;
        };
        let controller = self
            .live_permanent(self.lookup_current_permanent(source).unwrap())
            .controller;
        let definition = face.definition_id;
        let program = program.clone();
        let id = self.state.id_gen_mut().next_id();
        let copy = Object::from_definition(
            id,
            controller,
            definition,
            program,
            crate::state::game_object::ObjectKind::Card,
        );
        let object = self.create_spell_copy(copy, id, controller, ZoneType::Exile);
        self.state.cast_permissions_mut().grant(PlayGrant {
            source: Some(source),
            keyword: Some(PlayKeyword::Prepared),
            ..PlayGrant::new(
                object,
                controller,
                PlayDuration::WhileSourceOnBattlefield,
                PlayTerms::default(),
            )
        });
    }

    /// Count permanents a player controls matching a predicate (e.g.
    /// "for each Island you control").
    pub(crate) fn count_battlefield_matching(
        &self,
        player: PlayerId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> usize {
        self.with_layer_board(|board| {
            board
                .matching_permanents(self, player, predicate, asker)
                .count()
        })
    }

    /// Count cards in a player's graveyard matching a predicate (e.g.
    /// "Lesson cards in your graveyard").
    pub(crate) fn count_graveyard_matching(
        &self,
        player: PlayerId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> usize {
        self.state
            .zone_cards(ZoneType::Graveyard, player)
            .filter(|card| {
                self.object_matches_predicate(self.state.object_of(*card), predicate, asker)
            })
            .count()
    }

    pub(crate) fn emit(&mut self, mut event: GameEvent) {
        if self.record_viewer_history {
            crate::agent::policy_history::record(self, &event);
        }
        // A pending gain keeps its ordinal even if more gains commit before
        // trigger matching. Life loss counts the applied amount (CR 119.3).
        if let GameEvent::LifeChanged {
            player,
            old,
            new,
            gain_ordinal,
        } = &mut event
        {
            if let Some(ordinal) = self.state.record_life_change(*player, *old, *new) {
                *gain_ordinal = ordinal;
            }
        }
        match &event {
            GameEvent::LoyaltyAbilityActivated { player, .. } => {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(*player, PlayerHistoryFact::LoyaltyActivations)
                        .loyalty_abilities_activated,
                    1,
                );
            }
            GameEvent::Scried { player } => {
                self.state
                    .record_player(*player, PlayerHistoryFact::Scried)
                    .scried = true;
            }
            GameEvent::Surveilled { player } => {
                self.state
                    .record_player(*player, PlayerHistoryFact::Surveilled)
                    .surveilled = true;
            }
            GameEvent::Proliferated { player } => {
                self.state
                    .record_player(*player, PlayerHistoryFact::Proliferated)
                    .proliferated = true;
            }
            GameEvent::FacedDilemma { player } => {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(*player, PlayerHistoryFact::DilemmasFaced)
                        .dilemmas_faced,
                    1,
                );
            }
            GameEvent::LibrarySearched { player } => {
                self.state
                    .record_player(*player, PlayerHistoryFact::SearchedLibrary)
                    .searched_library = true;
            }
            _ => {}
        }
        if self.public_facts.is_some() {
            self.record_public_event(&event);
        }
        self.presentation_event(&event);
        self.state.pending_events_mut().push(event.clone());
        if self.record_viewer_history {
            self.state.observation_events_mut().push(event.clone());
        }
        self.state.events_mut().push(event);
    }

    /// Offer `event` to triggered abilities only: it joins no ledger,
    /// observation or policy history, because it restates what those
    /// already record in another shape.
    pub(crate) fn emit_trigger_event(&mut self, event: GameEvent) {
        self.state.pending_events_mut().push(event);
    }

    /// Publish an additive viewer fact in the committed observation window
    /// without changing trigger matching or the rules-event ledger.
    /// Presentation projection consumes these facts; policy encoders filter
    /// their event types.
    pub(crate) fn emit_observation_event(&mut self, event: GameEvent) {
        if !self.record_viewer_history {
            return;
        }
        self.presentation_event(&event);
        self.state.observation_events_mut().push(event);
    }

    #[must_use]
    pub(crate) fn push_spell_to_stack(
        &mut self,
        appearance: LatestAppearance,
        controller: PlayerId,
        answers: TargetAnswers,
        cast: CastChoices,
    ) -> Option<LatestAppearance> {
        let prior = appearance.id();
        let cast_from = self.cast_origin_zone(prior, cast);
        if cast_from.is_none() {
            self.remember_outside_game_play(prior);
        }
        // CR 400.7g, h: the spell is the object the card became on the stack.
        let arrival = self
            .move_object_with_entry(
                appearance,
                ZoneType::Stack,
                ZoneEntry {
                    profile: cast.profile,
                    library_departure: LibraryDeparture::top_if(self.is_library_top(prior)),
                    ..Default::default()
                },
            )?
            .arrival;
        let object = arrival.id();
        if self.state.zones.zone_of(object) != Some(ZoneType::Stack) {
            return None;
        }
        self.spend_play_route(controller, prior, cast);
        let id = self.state.id_gen_mut().next_id();
        let source_definition_id = self.state[object].definition_id;
        self.push_to_stack(StackObject::Spell(SpellOnStack {
            id,
            object,
            controller,
            cast_from,
            from_prepared: cast.from_prepared,
            profile: cast.profile,
            leave_stack: cast.leave_stack,
            source_definition_id,
            answers,
            kicked: cast.kicked,
            x: cast.x,
            replicate: cast.replicate,
            storm: 0,
            casualty: Vec::new(),
            conspire: cast.conspire,
            chosen_modes: Vec::new(),
            spent: Default::default(),
            extra_entry_counters: None,
            sneak_defender: None,
        }));
        Some(arrival)
    }

    pub(crate) fn push_to_stack(&mut self, stack_object: StackObject) {
        if self.ability_coverage.is_some() {
            self.coverage_stack(&stack_object);
        }
        self.state.stack_objects_mut().push(stack_object);
    }

    pub(crate) fn remove_stack_ability(&mut self, id: PublicId) -> Option<StackObject> {
        let index = self.stack_index_of(Target::StackAbility(id))?;
        let ability = self.state.stack_objects_mut().remove(index);
        self.retain_departed(Target::StackAbility(id), |_| {
            Departed::Ability(ability.clone())
        });
        Some(ability)
    }

    pub(crate) fn stack_is_empty(&self) -> bool {
        self.state.stack_objects.is_empty()
    }

    /// Ask after replacements have fixed the destination and before any
    /// member of the simultaneous batch has moved (CR 713.8).
    pub(super) fn meld_order_choice(
        &self,
        pending: &PendingEvent,
        effect_controller: Option<PlayerId>,
    ) -> Option<Decision> {
        let ProposedEvent::ZoneMove { object_id, to, .. } = pending.event else {
            return None;
        };
        if pending.second_card_first.is_some() {
            return None;
        }
        let second = self.state.zones.melded_card(object_id)?;
        let first = self.state.card_of(object_id).expect("melded primary card");
        Some(Decision::OrderMeldedCards {
            player: match to {
                ZoneType::Exile => effect_controller?,
                ZoneType::Library | ZoneType::Graveyard => self.state.cards[first].owner,
                _ => return None,
            },
            cards: [first, second],
        })
    }

    pub(super) fn order_meld_arrivals(
        &mut self,
        result: &mut EventResult,
        second_first: bool,
        binding: &EventBinding,
    ) {
        result.meld_partner_first = second_first;
        let mut arrivals = result.arrivals();
        let (Some(first), Some(second)) = (arrivals.next(), arrivals.next()) else {
            return;
        };
        let owner = self.state[first].owner;
        match self.state.zones.zone_of(first) {
            // The instruction places both arrivals together at its stated depth.
            Some(ZoneType::Library)
                if matches!(
                    binding,
                    EventBinding::Moved {
                        library_end: Some(end),
                        ..
                    } if *end != LibraryEnd::Top
                ) => {}
            Some(ZoneType::Library) => {
                self.place_library_arrival(owner, first, usize::MAX);
                self.arrange_library_objects(owner, &[first, second]);
            }
            // Exile appends appearances in timestamp order (earliest first).
            Some(ZoneType::Exile) if second_first => {
                self.state
                    .zones
                    .reposition(ZoneType::Exile, owner, second, usize::MAX)
            }
            Some(ZoneType::Graveyard) => {
                self.state
                    .zones
                    .reposition(ZoneType::Graveyard, owner, first, usize::MAX)
            }
            _ => {}
        }
    }

    /// Place the surviving arrivals of one event in draw order. The owner
    /// knows the relative order they chose for two constituent cards.
    pub(super) fn place_library_arrivals(&mut self, result: &EventResult, end: LibraryEnd) {
        let mut arrivals = result
            .arrivals()
            .filter(|object| self.state.zones.zone_of(*object) == Some(ZoneType::Library));
        let Some(first) = arrivals.next() else {
            return;
        };
        let second = arrivals.next(); // A melded permanent has two physical cards.
        let owner = self.state[first].owner;
        let index = self.library_index(owner, end, 1 + usize::from(second.is_some()));
        self.place_library_arrival(owner, first, index);
        if let Some(second) = second {
            // Inserting both at the same index leaves the first chosen on top.
            self.place_library_arrival(owner, second, index);
            self.arrange_library_objects(owner, &[first, second]);
        }
    }

    /// The index (0 is the bottom) that puts `count` cards already in
    /// `owner`'s library at `end`. A library too short for "Nth from the
    /// top" puts them on the bottom (CR 401.5).
    pub(crate) fn library_index(&self, owner: PlayerId, end: LibraryEnd, count: usize) -> usize {
        match end {
            LibraryEnd::Top => usize::MAX,
            LibraryEnd::Bottom | LibraryEnd::BottomRandom => 0,
            LibraryEnd::FromTop(n) => self
                .state
                .zones
                .size(ZoneType::Library, owner)
                .saturating_sub(usize::from(n.max(1)) - 1 + count),
        }
    }

    /// Reposition an arrival both players could follow from its zone move.
    pub(super) fn place_library_arrival(
        &mut self,
        owner: PlayerId,
        object: ObjectId,
        index: usize,
    ) {
        let from = self
            .library_from_top(owner)
            .position(|card| card == object)
            .expect("arrival in library");
        let last = self.state.zones.size(ZoneType::Library, owner) - 1;
        let to = last.saturating_sub(index);
        self.state.known_library_mut(owner).move_position(from, to);
        self.state.reposition_library(owner, object, index);
        self.assert_library_knowledge();
    }

    /// Return the object this move made (CR 400.7j), even if a consequent
    /// event moves it again. A move that does not happen (the object is
    /// already there, or already gone) returns `object` itself.
    pub fn move_object(&mut self, object: ObjectId, to_zone: ZoneType) -> ObjectId {
        let Some(appearance) = self.latest_appearance(object) else {
            self.refresh_visible_cards();
            return object;
        };
        self.move_appearance(appearance, to_zone)
            .map_or(object, |moved| moved.arrival.into_id())
    }

    #[must_use]
    pub(crate) fn move_appearance(
        &mut self,
        appearance: LatestAppearance,
        to_zone: ZoneType,
    ) -> Option<Transition> {
        let arrival = self.move_object_with_entry(appearance, to_zone, ZoneEntry::default());
        self.refresh_visible_cards();
        arrival
    }

    /// Move the top card of a library, shifting remembered positions.
    pub(crate) fn move_library_top(
        &mut self,
        appearance: LatestAppearance,
        to_zone: ZoneType,
    ) -> Option<Transition> {
        let arrival = self.move_object_with_entry(appearance, to_zone, ZoneEntry::library_top());
        self.refresh_visible_cards();
        arrival
    }

    /// Put the selected card onto the battlefield face down in a fixture.
    pub fn manifest(&mut self, object: ObjectId, controller: PlayerId) -> ObjectId {
        self.latest_appearance(object)
            .and_then(|appearance| {
                self.move_object_with_entry(
                    appearance,
                    ZoneType::Battlefield,
                    ZoneEntry::manifested(controller),
                )
            })
            .map_or(object, |moved| moved.arrival.into_id())
    }

    #[must_use]
    pub(crate) fn move_object_with_entry(
        &mut self,
        appearance: LatestAppearance,
        to_zone: ZoneType,
        entry: ZoneEntry,
    ) -> Option<Transition> {
        let object = appearance.into_id();
        if !self.state.zones.is_latest(object) {
            return None;
        }
        let event = self.zone_move_proposal(object, to_zone, entry);
        let batch = self.event_batch(EventBinding::None, [event]);
        self.complete_immediate_batch(batch)
            .into_iter()
            .next()
            .and_then(|result| result.transition)
    }

    pub(crate) fn zone_move_proposal(
        &self,
        object_id: ObjectId,
        to_zone: ZoneType,
        entry: ZoneEntry,
    ) -> ProposedEvent {
        ProposedEvent::ZoneMove {
            object_id,
            from: self.state.zones.zone_of(object_id),
            to: to_zone,
            entry: entry.for_zone(to_zone),
        }
    }

    /// The face that would enter (CR 712.11a, 712.11b). A missing face or an
    /// instant or sorcery face cannot enter the battlefield (CR 304.4, 307.4).
    pub(super) fn battlefield_entry_face(
        &self,
        object: ObjectId,
        entry: &ZoneEntry,
    ) -> Option<&PrintedCharacteristics> {
        let object = self.state.entry_object(object);
        let face: &PrintedCharacteristics = match entry.face {
            EntryFace::FaceDown => PrintedCharacteristics::face_down(),
            _ if entry.entry_copy => object,
            EntryFace::Front => object,
            EntryFace::ModalBack => {
                &default_content_pack()
                    .back_face_row(object.retained_base().0)?
                    .1
                    .printed
            }
            EntryFace::Transformed => {
                let pack = default_content_pack();
                let back = pack.transforming_faces(object)?.back.0;
                &pack.definition(back)?.printed
            }
            EntryFace::Melded { result, .. } => {
                default_content_pack().definition(result)?.printed.as_ref()
            }
        };
        (!face.types.is_instant_or_sorcery()).then_some(face)
    }

    /// Retain decklist evidence and update zone knowledge before the move.
    #[inline]
    pub(super) fn forget_zone_departure(
        &mut self,
        prior_object: ObjectId,
        old_zone: Option<ZoneType>,
        to_zone: ZoneType,
        entry: &ZoneEntry,
    ) -> Option<CardDefId> {
        let owner = self.state.entry_object(prior_object).owner;
        match old_zone {
            Some(ZoneType::Library) => {
                self.remember_library_decklist(owner);
                self.state
                    .library_order_pins_mut(owner)
                    .remove(&prior_object);
                let position = (entry.library_departure != LibraryDeparture::Unspecified)
                    .then(|| {
                        self.library_from_top(owner)
                            .position(|object| object == prior_object)
                    })
                    .flatten();
                if let Some(position) = position {
                    // An earlier card of the batch may stay for a shuffle, so
                    // the departing card is not always the top.
                    self.state
                        .known_library_mut(owner)
                        .remove_position(position)
                } else {
                    debug_assert!(
                        entry.library_departure == LibraryDeparture::Unspecified,
                        "departing library card is in its library"
                    );
                    self.state.known_library_mut(owner).forget_order();
                    None
                }
            }
            Some(ZoneType::Hand) if to_zone != ZoneType::Hand => {
                let seen = ((to_zone != ZoneType::Library || entry.shuffle_library == Some(true))
                    && !entry.is_face_down())
                .then(|| self.state.entry_object(prior_object).definition_id);
                self.forget_hand_card(owner, seen);
                None
            }
            // A visible face-down card can also lose its inspection permission.
            Some(zone)
                if zone != ZoneType::Hand
                    && (matches!(to_zone, ZoneType::Hand | ZoneType::Library)
                        || entry.is_face_down()) =>
            {
                self.remember_decklist(owner, &[]);
                None
            }
            _ => None,
        }
    }

    /// Install a battlefield appearance and its paired permanent row.
    #[inline]
    pub(super) fn install_permanent(
        &mut self,
        object: ObjectId,
        controller: PlayerId,
        entry: ZoneEntry,
        entry_turn: u32,
        without_continuous_control: bool,
    ) -> PermanentId {
        let id = PermanentId(self.state.permanents.len());
        let target = entry.attack_target;
        let public_id = self.state.id_gen_mut().next_id();
        let permanent = entry.permanent(
            public_id,
            object,
            &self.state[object],
            controller,
            entry_turn,
            without_continuous_control,
        );
        self.state.permanents.push(Some(permanent));
        self.state.object_to_permanent[object.slot()] = Some(id);
        // Only a creature enters attacking (CR 506.3, 508.4): a noncreature
        // copy of an animated permanent stays out of combat.
        if let Some(target) = target {
            if self.state.combat.is_some() && self.characteristics(id).types.is_creature() {
                let combat = self.state.combat.as_mut().expect("combat");
                combat.attack_targets.push((id, Some(target)));
                combat.attacker_to_blockers.entry(id).or_default();
                self.state.permanents[id]
                    .as_mut()
                    .expect("installed permanent")
                    .attacking = true;
            }
        }
        id
    }

    /// Return the appearance minted by this move (CR 400.7), including
    /// the initial appearance of an object entering its first zone.
    pub(crate) fn commit_zone_move(
        &mut self,
        prior: LatestAppearance,
        to_zone: ZoneType,
        mut entry: ZoneEntry,
        shown_printing: Option<CardDefId>,
        departing_lki: Option<PermanentLki>,
        followups: &mut Vec<ProposedEvent>,
    ) -> Option<Transition> {
        let prior_object = prior.id();
        let old_zone = self.state.zones.zone_of(prior_object);
        // CR 111.8: a token that has left the battlefield can't move to
        // another zone; it waits where it is to cease to exist (CR 704.5d).
        if old_zone.is_some_and(|zone| zone != ZoneType::Battlefield)
            && self.state[prior_object].kind() == crate::state::game_object::ObjectKind::Token
        {
            return None;
        }
        let object = self.state.entry_object(prior_object);
        let owner = object.owner;
        let definition = object.definition_id;
        let is_card = object.is_card();
        let public_source = old_zone.is_some_and(|zone| {
            zone.is_public()
                && !(zone == ZoneType::Exile && self.is_face_down_in_exile(prior_object))
        });
        if object.is_card() && old_zone == Some(ZoneType::Library) && to_zone == ZoneType::Graveyard
        {
            super::turn::saturating_bump(
                &mut self
                    .state
                    .record_player(owner, PlayerHistoryFact::CardsFromLibraryToGraveyard)
                    .cards_from_library_to_graveyard,
                1,
            );
        }
        if is_card && old_zone.is_some_and(|zone| zone != to_zone) {
            if old_zone == Some(ZoneType::Graveyard) {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(owner, PlayerHistoryFact::CardsLeftGraveyard)
                        .cards_left_graveyard,
                    1,
                );
            }
            if to_zone == ZoneType::Exile {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(owner, PlayerHistoryFact::CardsPutIntoExile)
                        .cards_put_into_exile,
                    1,
                );
            }
        }
        let known_top = self.forget_zone_departure(prior_object, old_zone, to_zone, &entry);
        let holder = match (to_zone, entry.controller) {
            (ZoneType::Battlefield, Some(controller)) => controller,
            _ => owner,
        };
        let entry_face_down = entry.is_face_down();
        let event_controller = departing_lki.as_ref().map_or(holder, |lki| lki.controller);
        let second = departing_lki.and_then(|lki| {
            let history = self.state.record_players(
                lki.controller,
                &[
                    PlayerHistoryFact::PermanentsLeft,
                    PlayerHistoryFact::NonlandPermanentsLeft,
                    PlayerHistoryFact::CreaturesDied,
                ],
            );
            super::turn::saturating_bump(&mut history.permanents_left, 1);
            super::turn::saturating_bump(
                &mut history.nonland_permanents_left,
                u16::from(!lki.was_land()),
            );
            super::turn::saturating_bump(
                &mut history.creatures_died,
                u16::from(to_zone == ZoneType::Graveyard && lki.was_creature()),
            );
            if to_zone == ZoneType::Hand {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(owner, PlayerHistoryFact::PermanentsReturnedToHand)
                        .permanents_returned_to_hand,
                    1,
                );
            }
            if to_zone == ZoneType::Graveyard && self.state.combat.is_some() {
                if let Some(exposure) = self.exposure_mut() {
                    exposure.combat.deaths.insert(lki.permanent);
                }
            }
            self.retire_permanent(lki)
        });
        let cast = match (old_zone == Some(ZoneType::Stack))
            .then(|| self.stack_index_of(Target::StackSpell(prior_object)))
            .flatten()
            .map(|index| self.state.stack_objects_mut().remove(index))
        {
            Some(StackObject::Spell(spell)) => {
                let lki = self.snapshot_spell_lki(&spell);
                let cast = (to_zone == ZoneType::Battlefield).then(|| SpellEntry {
                    x: spell.x,
                    kicked: spell.kicked,
                    payment: self.state[spell.object]
                        .is_card()
                        .then(|| lki.spent.clone()),
                    cast_from: self.state[spell.object]
                        .is_card()
                        .then_some(spell.cast_from)
                        .flatten(),
                    cast_keyword: lki.spent.cast_keyword(),
                });
                let object = spell.object;
                self.retain_departed_spell(spell);
                self.state.spell_lki_mut().insert(object, lki);
                cast
            }
            _ => None,
        };

        let mut transition = self
            .state
            .mint_appearance(prior, holder, to_zone, entry.entry_copy);
        let departed = transition.departed;
        let object_id = transition.arrival.id();
        // Showing the front face is a no-op; a mutable object borrow would
        // invalidate every battlefield characteristic.
        if !entry.profile.is_front() {
            entry.show_profile(&mut self.state[object_id]);
        }
        if let Some(player) = entry.adventure_player {
            if self.state[object_id].is_card() {
                // CR 716.3d: "play", so a land face is playable from exile.
                let play_lands = self.state[object_id].types.is_land();
                self.state
                    .cast_permissions_mut()
                    .grant(crate::flow::cast_permission::PlayGrant {
                        keyword: Some(PlayKeyword::Adventure),
                        ..crate::flow::cast_permission::PlayGrant::new(
                            object_id,
                            player,
                            PlayDuration::WhileInZone,
                            PlayTerms {
                                face: PlayFace::FrontOnly,
                                play_lands,
                                ..PlayTerms::default()
                            },
                        )
                    });
            }
        }
        if entry.rebound == Some(crate::flow::proposed_event::Rebound::Exiled)
            && self.state[object_id].is_card()
        {
            self.schedule_rebound(object_id);
        }
        let entered_definition = self.state[object_id].definition_id;
        // A copied or transformed source can restore a different printing.
        let public_printing = shown_printing
            .or(public_source.then_some(definition))
            .and_then(CardDefId::catalog_id)
            .filter(|&shown| shown == entered_definition);
        if to_zone == ZoneType::Library {
            self.state.library_order_pins_mut(owner).insert(object_id);
            let own = public_printing.or_else(|| {
                (old_zone == Some(ZoneType::Hand) && entered_definition == definition)
                    .then_some(entered_definition)
            });
            self.state
                .known_library_mut(owner)
                .insert_top(public_printing, own);
        }
        if to_zone == ZoneType::Hand
            && (known_top == Some(entered_definition)
                || (shown_printing.and_then(CardDefId::catalog_id) == Some(entered_definition)
                    && self.state[object_id].is_card()))
        {
            *self
                .state
                .known_hand_mut(owner)
                .entry(entered_definition)
                .or_default() += 1;
        }
        if to_zone == ZoneType::Graveyard {
            self.state.record_graveyard_arrival(
                object_id,
                GraveyardArrival::from_move(old_zone, entry.discard.is_some()),
            );
        }
        if to_zone == ZoneType::Exile && entry_face_down {
            self.state
                .cast_permissions_mut()
                .face_down
                .push(FaceDownExile::new(object_id));
        }
        if to_zone == ZoneType::Exile && !entry.counters.is_empty() {
            self.state
                .object_counters
                .insert(object_id, entry.counters.clone());
        }

        let discard = entry.discard;
        let visible = !entry_face_down && !matches!(to_zone, ZoneType::Hand | ZoneType::Library)
            || entry.shuffle_library == Some(true);
        let entered_permanent = (to_zone == ZoneType::Battlefield).then(|| {
            if let EntryFace::Melded { partner, .. } = entry.face {
                let partner_slot = self.state.zones.join_melded_card(object_id, partner);
                self.capture_object_move(partner_slot, old_zone, Some(to_zone), holder);
            }
            entry.show_battlefield_face(&mut self.state[object_id]);
            let prepared = entry.prepared;
            let entry_modifications = entry.entry_modifications.take();
            if old_zone == Some(ZoneType::Stack) {
                self.state
                    .effects
                    .retarget_damage_source(prior_object, object_id);
            }
            // CR 400.7a: abilities an effect gave a permanent spell stay on
            // the permanent it becomes.
            let carried: Vec<ContinuousEffect> = if old_zone == Some(ZoneType::Stack) {
                self.state
                    .effects
                    .on(prior_object)
                    .filter(|record| {
                        matches!(
                            record.modification,
                            Modification::AddKeywords(_) | Modification::GrantTriggered(_)
                        )
                    })
                    .map(|record| ContinuousEffect {
                        affected: Affected::Object(object_id),
                        ..record.clone()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let linked_exiles: Vec<ObjectId> = cast
                .as_ref()
                .and_then(|entry| entry.payment.as_ref())
                .map(|receipt| {
                    receipt
                        .contributed(How::Exiled, Toward::LinkedExile)
                        .collect()
                })
                .unwrap_or_default();
            // CR 702.62a, 702.109a: copies aren't cast, and only a creature
            // spell gains haste.
            let cast_keyword = cast.as_ref().and_then(|cast| cast.cast_keyword);
            let hasty_cast = self.state[object_id].types.is_creature()
                && cast.as_ref().is_some_and(|cast| {
                    cast.payment.is_some()
                        && matches!(
                            cast.cast_keyword,
                            Some(PlayKeyword::Suspend | PlayKeyword::Dash)
                        )
                });
            entry.spell = entry.spell.or_else(|| cast.map(std::sync::Arc::new));
            let permanent_id =
                self.install_permanent(object_id, holder, entry, self.state.turn.turn_number, true);
            // CR 607.2a, 400.7d: cards exiled to pay the spell's cost stay
            // linked to the permanent it becomes.
            for exiled_object in linked_exiles {
                if self.state.zones.zone_of(exiled_object) == Some(ZoneType::Exile) {
                    let ability_set = self.linked_to_printed(object_id).set;
                    self.state
                        .link_exile(object_id, ability_set, exiled_object, None);
                }
            }
            self.push_effects(carried);
            if hasty_cast {
                let duration = if cast_keyword == Some(PlayKeyword::Dash) {
                    EffectDuration::Indefinite
                } else {
                    EffectDuration::WhileYouControlAffected
                };
                self.grant_cast_haste(object_id, holder, duration);
            }
            let printed_land = self.state[object_id].types.is_land();
            let is_land = entry_modifications
                .as_ref()
                .map_or(printed_land, |entry| entry.is_land(printed_land));
            if let Some(entry) = entry_modifications {
                // CR 611.2e: install the records before any entry observers run.
                let timestamp = self.live_permanent(permanent_id).timestamp;
                self.push_effects(entry.modifications.iter().map(|modification| {
                    ContinuousEffect {
                        timestamp,
                        source: entry.source,
                        controller: entry.controller,
                        affected: Affected::Object(object_id),
                        modification: modification.clone(),
                        duration: EffectDuration::Indefinite,
                        source_object: None,
                    }
                }));
            }
            self.state.record_entered(object_id, holder);
            if is_land {
                self.state
                    .record_player(holder, PlayerHistoryFact::LandEntered)
                    .land_entered = true;
            }
            if prepared {
                self.prepare(permanent_id);
            }
            permanent_id
        });

        self.capture_object_move(object_id, old_zone, Some(to_zone), event_controller);
        let event = GameEvent::CardMoved {
            object_id,
            departed: old_zone.and(departed).map(DepartedObject::id),
            from: old_zone,
            to: to_zone,
            controller: event_controller,
            discarded: discard.is_some(),
            face_down: entry_face_down,
            public_source,
            visible,
        };
        self.emit(event);
        if discard == Some(crate::flow::proposed_event::DiscardCause::Cleanup) {
            self.presentation_cleanup_discard();
        }
        if let Some(permanent) = entered_permanent {
            let counters = self.state.permanents[permanent]
                .as_ref()
                .expect("entered")
                .counters
                .clone();
            for (kind, count) in counters.iter() {
                self.emit_counters_put(permanent, kind, count, count, holder, false);
            }
        }
        if let Some(departed) = departed {
            if old_zone == Some(ZoneType::Battlefield) {
                self.handle_leaves_battlefield(departed, to_zone, followups);
            } else if matches!(
                old_zone,
                Some(ZoneType::Stack | ZoneType::Graveyard | ZoneType::Exile)
            ) && self.state.effects.on(departed.id()).next().is_some()
            {
                self.end_effects_on(departed.id());
            }
        }
        transition.meld_arrival = second.map(|second| {
            let arrival = self
                .state
                .mint_appearance(second, owner, to_zone, false)
                .arrival;
            let object = arrival.id();
            if to_zone == ZoneType::Library {
                self.state.library_order_pins_mut(owner).insert(object);
                let definition = self.state[object].definition_id;
                self.state
                    .known_library_mut(owner)
                    .insert_top(None, Some(definition));
            }
            if to_zone == ZoneType::Graveyard {
                self.state
                    .record_graveyard_arrival(object, GraveyardArrival::from_move(old_zone, false));
                // CR 713.8: a second physical card arrives, with no second
                // permanent departing. The primary move represents both in
                // the public event history.
                self.emit_trigger_event(GameEvent::CardMoved {
                    object_id: object,
                    departed: None,
                    from: old_zone,
                    to: to_zone,
                    controller: event_controller,
                    discarded: false,
                    face_down: false,
                    public_source,
                    visible: true,
                });
            }
            self.capture_object_move(object, old_zone, Some(to_zone), event_controller);
            arrival
        });
        self.assert_library_knowledge();
        Some(transition)
    }

    /// `player` bent: record the kind in their turn history and emit the
    /// event "whenever you waterbend, earthbend, firebend, or airbend" reads.
    pub(crate) fn record_bending(&mut self, player: PlayerId, kind: crate::flow::turn::Bending) {
        self.state
            .record_player(player, PlayerHistoryFact::Bent)
            .bent |= kind as u8;
        self.emit(GameEvent::Bent { player, kind });
    }

    /// Whether this cause can turn the permanent's physical faces over
    /// under its current abilities (CR 701.27, 702.145).
    pub fn can_transform(&self, permanent: PermanentId, cause: TransformCause) -> bool {
        self.with_layer_board(|board| self.transformed_faces(board, permanent, cause).is_some())
    }

    /// The faces as they would be shown after a legal transform. A copy can
    /// override both physical faces. Otherwise an instant or sorcery face
    /// cannot turn up on the battlefield (CR 701.27e).
    pub(super) fn transformed_faces(
        &self,
        board: &LayerBoard,
        permanent: PermanentId,
        cause: TransformCause,
    ) -> Option<TransformingFaces> {
        let object = &self.state[self.permanent_object(permanent)?];
        let mut faces = default_content_pack().transforming_faces(object)?;
        faces.back_up = !faces.back_up;
        if !object.copy_overrides_faces() && faces.shown().1.types.is_instant_or_sorcery() {
            return None;
        }
        let keywords = board.view(permanent).keywords;
        let daybound = keywords.has(Keyword::Daybound);
        let nightbound = keywords.has(Keyword::Nightbound);
        // Each bound keyword forbids transforms caused by any other ability.
        let allowed = match cause {
            TransformCause::Instruction => !daybound && !nightbound,
            TransformCause::DayNight => match self.state.turn.day_night {
                Some(DayNight::Night) => faces.back_up && daybound && !nightbound,
                Some(DayNight::Day) => !faces.back_up && nightbound && !daybound,
                None => false,
            },
        };
        allowed.then_some(faces)
    }

    /// Transform in place and match triggers before the next instruction
    /// can change the permanent's abilities (CR 603.2, 701.27f).
    pub fn transform_permanent(&mut self, permanent: PermanentId, cause: TransformCause) {
        let faces = self.with_layer_board(|board| self.transformed_faces(board, permanent, cause));
        if let Some(faces) = faces {
            self.commit_transforms(&[(permanent, faces)]);
            self.process_game_events();
        }
    }

    /// Install the faces chosen from one layer view. Determine control from
    /// the completed board before emitting events in their original order.
    pub(super) fn commit_transforms(&mut self, transforms: &[(PermanentId, TransformingFaces)]) {
        for (id, faces) in transforms {
            let permanent = self.state.permanents[*id].as_mut().unwrap();
            permanent.transforms += 1;
            let object = permanent.object;
            self.state[object].show_transforming_face(faces.clone());
        }
        self.refresh_control();
        for &(permanent, _) in transforms {
            self.perform_transform_actions(permanent);
            self.emit(GameEvent::PermanentTransformed { permanent });
        }
    }

    /// The "as this transforms" replacements of the face now showing, unless
    /// the permanent has lost its abilities (CR 614.12).
    fn perform_transform_actions(&mut self, id: PermanentId) {
        let Some(permanent) = self.state.permanents[id].as_ref() else {
            return;
        };
        let (object, controller) = (permanent.object, permanent.controller);
        let actions: Vec<TransformAction> = self
            .copiable_printed(object)
            .replacement_effects
            .iter()
            .filter_map(|effect| match effect {
                ReplacementEffect::AsTransforms(action) => Some(action.clone()),
                _ => None,
            })
            .collect();
        if actions.is_empty()
            || self.with_layer_board(|board| {
                board
                    .view(id)
                    .printed_replacements(self.copiable_printed(object))
                    .is_empty()
            })
        {
            return;
        }
        for action in actions {
            match action {
                TransformAction::CreateEmblem { emblem } => {
                    self.create_emblem(&emblem, controller);
                }
                TransformAction::ChooseOpponent => {
                    let opponent = ValueChoice::Opponent(self.next_player(controller));
                    if let Some(permanent) = self.state.permanents[id].as_mut() {
                        permanent.chosen = Some(Arc::new(opponent));
                    }
                }
            }
        }
    }

    /// Add `objects` to the creatures `id` chose. A permanent already holding
    /// another kind of answer keeps it.
    pub(crate) fn record_chosen_objects(&mut self, id: PermanentId, objects: Vec<ObjectId>) {
        let Some(permanent) = self.state.permanents[id].as_ref() else {
            return;
        };
        let mut chosen = match permanent.chosen.as_deref() {
            None => Vec::new(),
            Some(ValueChoice::Objects(chosen)) => chosen.clone(),
            Some(_) => return,
        };
        let before = chosen.len();
        for object in objects {
            if !chosen.contains(&object) {
                chosen.push(object);
            }
        }
        if chosen.len() > before {
            if let Some(permanent) = self.state.permanents[id].as_mut() {
                permanent.chosen = Some(Arc::new(ValueChoice::Objects(chosen)));
            }
        }
    }

    /// The appearances the permanent `source` recorded as its chosen
    /// creatures, while it remains on the battlefield.
    pub(crate) fn chosen_objects(&self, source: ObjectId) -> &[ObjectId] {
        match self
            .state
            .permanent_of(source)
            .and_then(|id| self.state.permanents[id].as_ref())
            .and_then(|permanent| permanent.chosen.as_deref())
        {
            Some(ValueChoice::Objects(chosen)) => chosen,
            _ => &[],
        }
    }

    /// Give `controller` control of a battlefield permanent (CR 108.4): it
    /// moves to their battlefield without changing zones, and has not been
    /// under their control continuously since their turn began (CR 302.6).
    /// "For as long as you control" effects of its previous controller end.
    pub(super) fn commit_control_change(
        &mut self,
        permanent_id: PermanentId,
        controller: PlayerId,
        returned: Option<bool>,
        rule: Option<PresentationRule>,
    ) {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return;
        };
        if permanent.controller == controller {
            return;
        }
        let object_id = permanent.object;
        let returned = returned.unwrap_or(controller == permanent.entry_controller());
        if self.state[object_id].is_face_down() {
            self.remember_decklist(self.state[object_id].owner, &[]);
        }
        if let Some(combat) = &mut self.state.combat {
            combat.remove_defender(object_id);
        }
        let state = &mut *self.state;
        let permanent = state.permanents[permanent_id].as_mut().unwrap();
        permanent.control_differs_from_entry = controller != permanent.entry_controller();
        let from = permanent.controller;
        permanent.controller = controller;
        permanent.without_continuous_control = true;
        state.place_object(object_id, controller, ZoneType::Battlefield);
        for record in &mut state.cast_permissions.face_down {
            if let Some(FaceDownViewer::Source { source, viewers }) = &mut record.viewer {
                if *source == object_id
                    && state.zones.zone_of(record.object) == Some(ZoneType::Exile)
                {
                    viewers.insert(controller);
                }
            }
        }
        self.remove_permanent_from_combat(permanent_id);
        self.presentation_control_changed(object_id, controller, returned, rule);
        self.emit(GameEvent::ControlChanged {
            object: object_id,
            permanent: permanent_id,
            from,
            to: controller,
        });
        if let Some(object) = self.permanent_object(permanent_id) {
            self.end_effects_for_control_change(object, controller);
        }
    }

    /// Remove a permanent from combat (CR 506.4), keeping its attacking flag
    /// aligned with `CombatState`.
    pub(crate) fn remove_permanent_from_combat(&mut self, permanent_id: PermanentId) {
        if let Some(permanent) = self.state.permanents[permanent_id].as_mut() {
            permanent.attacking = false;
        }
        if let Some(combat) = self.state.combat.as_mut() {
            combat.remove_from_combat(permanent_id);
        }
    }

    /// Retire the battlefield row while preserving its exact identity for
    /// abilities that still refer to it. Return the other component of a meld
    /// so the caller can place both physical cards.
    pub(super) fn retire_permanent(&mut self, mut lki: PermanentLki) -> Option<LatestAppearance> {
        let meld_partner = self.state.zones.separate_melded_card(lki.object);
        lki.meld_partner = meld_partner;
        self.state.object_to_permanent[lki.object.slot()] = None;
        self.state.clear_permanent_slot(lki.permanent);
        self.record_object_lki(lki);
        meld_partner.and_then(|partner| self.latest_appearance(partner))
    }

    /// Leave-the-battlefield bookkeeping: fire delayed triggers watching the
    /// object (earthbend returns) and end "exiled until this leaves" durations
    /// (Jailer links — the exiled card returns immediately, no stack).
    fn handle_leaves_battlefield(
        &mut self,
        departed: DepartedObject,
        to_zone: ZoneType,
        followups: &mut Vec<ProposedEvent>,
    ) {
        let departing_object = departed.id();
        // Delayed triggers watching this object fire as it dies (or is
        // exiled, for earthbend) and are dropped otherwise: they watched this
        // battlefield stint only.
        let watches = |trigger: &DelayedTrigger| match trigger.event {
            DelayedTriggerEvent::Leaves { watched, .. } => watched == departing_object,
            _ => false,
        };
        if self.state.delayed_triggers.iter().any(watches) {
            let (watching, kept): (Vec<_>, Vec<_>) =
                std::mem::take(self.state.delayed_triggers_mut())
                    .into_iter()
                    .partition(watches);
            *self.state.delayed_triggers_mut() = kept;
            let lki = departed.lki(self);
            let departed = lki.map(|lki| Target::Permanent(lki.permanent));
            let player = lki.map(|lki| lki.controller);
            for trigger in watching {
                let DelayedTriggerEvent::Leaves {
                    or_exiled,
                    controller,
                    ..
                } = trigger.event
                else {
                    continue;
                };
                let under = controller.is_any()
                    || player.is_some_and(|player| controller.includes(trigger.controller, player));
                if under
                    && (to_zone == ZoneType::Graveyard || (or_exiled && to_zone == ZoneType::Exile))
                {
                    let pending = self.fire_delayed_trigger(&trigger, departed, player);
                    pending.follows_departure = trigger.source_ref() == Some(departing_object);
                }
            }
        }

        // CR 400.7: continuous effects on the departing object end.
        self.end_effects_on(departing_object);

        // "Until this creature leaves the battlefield" durations end now:
        // linked exiled cards return under their owners' control.
        let departs = |link: &crate::flow::trigger::ExileLink| {
            link.source == departing_object && link.return_to.is_some()
        };
        let ended: Vec<_> = if self.state.exile_links.iter().any(departs) {
            let links = self.state.exile_links_mut();
            let (ended, kept) = std::mem::take(links).into_iter().partition(departs);
            *links = kept;
            ended
        } else {
            Vec::new()
        };
        for link in ended {
            let Ok(exiled_object) = self.state.object(link.exiled_object) else {
                continue;
            };
            let owner = exiled_object.owner;
            let exiled = link.exiled_object;
            if let Some(zone) = link
                .return_to
                .filter(|_| self.state.zones.contains(exiled, ZoneType::Exile, owner))
            {
                followups.push(self.zone_move_proposal(exiled, zone, ZoneEntry::default()));
            }
        }
    }

    pub(crate) fn assert_stack_consistent(&self) {
        #[cfg(debug_assertions)]
        {
            use std::collections::HashSet;

            let mut zone_spell_objects: Vec<ObjectId> = [PlayerId(0), PlayerId(1)]
                .into_iter()
                .flat_map(|player| {
                    self.state
                        .zones
                        .zone_objects(ZoneType::Stack, player)
                        .iter()
                        .copied()
                })
                .collect();

            let mut stack_spell_objects: Vec<ObjectId> = self
                .state
                .stack_objects
                .iter()
                .filter_map(|stack_object| match stack_object {
                    StackObject::Spell(spell) => Some(spell.object),
                    _ => None,
                })
                .collect();

            let mut seen = HashSet::new();
            for object in &stack_spell_objects {
                assert!(
                    seen.insert(*object),
                    "duplicate spell object on stack: {object:?} in {stack_spell_objects:?}"
                );
            }

            // Same objects in the stack zone and on the stack, as multisets.
            zone_spell_objects.sort_unstable();
            stack_spell_objects.sort_unstable();
            assert_eq!(
                zone_spell_objects, stack_spell_objects,
                "stack/zone spell mismatch: zone={zone_spell_objects:?}, stack={stack_spell_objects:?}"
            );
        }
    }

    /// Capture the final face and choices only when a trigger names the spell.
    fn retain_departed_spell(&mut self, spell: SpellOnStack) {
        let object = spell.object;
        self.retain_departed(Target::StackSpell(object), |game| {
            Departed::Spell(CopiableSpell {
                values: game.copiable_values(object),
                spell: SpellOnStack {
                    spent: spell.spent.without_mana(),
                    extra_entry_counters: None,
                    ..spell
                },
            })
        });
    }

    fn retain_departed(&mut self, departing: Target, snapshot: impl FnOnce(&Self) -> Departed) {
        let context = Some(departing);
        if !self
            .state
            .unplaced_triggers()
            .any(|trigger| trigger.context == context)
            && !self
                .state
                .stacked_triggers()
                .any(|trigger| trigger.context == context)
        {
            return;
        }
        let snapshot = Arc::new(snapshot(self));
        for trigger in self
            .state
            .unplaced_triggers_mut()
            .filter(|t| t.context == context)
        {
            trigger.departed = Some(Arc::clone(&snapshot));
        }
        for trigger in self
            .state
            .stacked_triggers_mut()
            .filter(|t| t.context == context)
        {
            trigger.departed = Some(Arc::clone(&snapshot));
        }
    }

    pub(super) fn snapshot_spell_lki(&self, spell: &SpellOnStack) -> SpellLki {
        let object = &self.state[spell.object];
        SpellLki {
            object: spell.object,
            definition_id: object.definition_id,
            controller: spell.controller,
            profile: spell.profile,
            mana_value: object.mana_value_with_x(spell.x),
            x: spell.x,
            cast_from: spell.cast_from,
            spent: spell.spent.clone(),
            colors: {
                let mut colors = object.colors();
                let added = self.global_added_colors();
                if added != 0 {
                    colors.extend(
                        crate::state::mana::Color::COLORS
                            .into_iter()
                            .filter(|c| added & c.bit() != 0),
                    );
                }
                colors
            },
            targets: spell.answers.chosen.clone(),
        }
    }

    /// Stack positions use the same exact spell or ability target as commands.
    pub(crate) fn stack_index_of(&self, target: Target) -> Option<usize> {
        self.state
            .stack_objects
            .iter()
            .rposition(|object| object.as_target() == target)
    }

    /// The card whose ability `id` is on the stack.
    pub(crate) fn stack_ability_source(&self, id: PublicId) -> Option<ObjectId> {
        let index = self.stack_index_of(Target::StackAbility(id))?;
        self.state.stack_objects[index].source_object()
    }

    pub(crate) fn spell_on_stack(&self, object: ObjectId) -> Option<&SpellOnStack> {
        self.state.stack_objects.iter().find_map(|item| match item {
            StackObject::Spell(spell) if spell.object == object => Some(spell),
            _ => None,
        })
    }

    /// A live spell announcement always names the stack appearance.
    pub(crate) fn announced_spell(&self, object: ObjectId) -> Result<&SpellOnStack, AgentError> {
        self.spell_on_stack(object)
            .ok_or_else(|| missing_announced_spell(object))
    }

    pub(super) fn announced_spell_mut(
        &mut self,
        object: ObjectId,
    ) -> Result<&mut SpellOnStack, AgentError> {
        let Some(index) =
            self.state.stack_objects.iter().position(
                |item| matches!(item, StackObject::Spell(spell) if spell.object == object),
            )
        else {
            return Err(missing_announced_spell(object));
        };
        let StackObject::Spell(spell) = &mut self.state.stack_objects_mut()[index] else {
            unreachable!("checked spell index");
        };
        Ok(spell)
    }
}

fn missing_announced_spell(object: ObjectId) -> AgentError {
    AgentError(format!("announced spell {object:?} is not on the stack"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        agent::observation::Observation,
        flow::{
            game::PendingChoice,
            payment::{CostComponent, Operation, Payment},
        },
        state::{mana::ManaCost, player::PlayerConfig, zone::ZoneType},
    };

    #[test]
    fn missing_announced_spell_returns_agent_error() {
        let deck = BTreeMap::from([("Mountain".to_string(), 40)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            1,
            false,
        );
        let player = PlayerId(0);
        let hand_object = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let expected = format!("announced spell {hand_object:?} is not on the stack");

        let read_err = game.announced_spell(hand_object).unwrap_err();
        assert_eq!(read_err.0, expected);

        let writes_before = game.state.writes();
        let write_err = game.announced_spell_mut(hand_object).unwrap_err();
        assert_eq!(write_err.0, expected);
        assert_eq!(game.state.writes(), writes_before);

        let operation = Operation::Spell {
            object: hand_object,
            cast: CastChoices::default(),
            next_spell_costs: Vec::new(),
        };
        let cost_err = game.cost_components(player, &operation).unwrap_err();
        assert_eq!(cost_err.0, expected);

        game.pending_choice = Some(PendingChoice::Pay {
            player,
            payment: Box::new(Payment {
                operation,
                owed: vec![CostComponent::mana(ManaCost::default())],
                receipt: Default::default(),
                stage: Default::default(),
            }),
        });
        let obs_err = Observation::try_new(&game, &[]).unwrap_err();
        assert_eq!(obs_err.0, expected);
    }
}
