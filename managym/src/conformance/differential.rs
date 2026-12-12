use std::collections::{BTreeMap, BTreeSet, HashSet};

mod proposals;
pub(super) use proposals::check_sampled_proposals;

use crate::{
    flow::{
        event::{DamageTarget, GameEvent},
        game::Game,
        turn::{CombatHitSource, DamageHistory, PlayerTurnHistory, RecordedCast, StepKind},
    },
    state::{
        ability::DayNight,
        game_object::{ObjectId, PermanentId, PlayerId},
        permanent::CounterKind,
        predicate::GraveyardArrival,
        zone::ZoneType,
    },
};

/// Scenario edits can set life without an event. The earlier ledger still
/// contributes to history and ordinals, but not to the edited life totals.
pub(super) struct LifeBaseline {
    life: [i32; 2],
    events: usize,
}

impl LifeBaseline {
    pub(super) fn capture(game: &Game) -> Self {
        Self {
            life: life_totals(game),
            events: game.state.events.len(),
        }
    }
}

fn life_totals(game: &Game) -> [i32; 2] {
    game.state.players.each_ref().map(|player| player.life)
}

#[derive(Default)]
struct TurnHistory {
    players: [PlayerTurnHistory; 2],
    casts: [Vec<RecordedCast>; 2],
    entry_seen: [bool; 2],
    plus_one_counters: [u32; 2],
    counters: [u32; 2],
}

#[derive(Default)]
struct HistoryFold {
    active: Option<PlayerId>,
    number: u32,
    completed: [u32; 2],
    step: Option<StepKind>,
    active_drew: bool,
    day_night: Option<DayNight>,
    life: [Option<i32>; 2],
    turn: TurnHistory,
    previous: Option<(PlayerId, TurnHistory)>,
    damage_pairs: DamageHistory,
    combat_hits: Vec<(PlayerId, ObjectId)>,
    dealt_combat: HashSet<ObjectId>,
    took_damage: HashSet<PermanentId>,
    attacks: BTreeMap<ObjectId, u32>,
    counters_put: BTreeSet<(ObjectId, PlayerId, CounterKind)>,
    graveyard: Vec<(ObjectId, GraveyardArrival, Option<ObjectId>)>,
    entered: Vec<(ObjectId, PlayerId)>,
}

fn equal<T: std::fmt::Debug + PartialEq + ?Sized>(
    property: &str,
    expected: &T,
    actual: &T,
) -> Result<(), String> {
    if expected == actual {
        Ok(())
    } else {
        Err(format!("{property}: expected {expected:?}, got {actual:?}"))
    }
}

fn permanent_object(game: &Game, id: PermanentId) -> Result<ObjectId, String> {
    game.permanent_object(id)
        .or_else(|| game.departed_permanent_lki(id).map(|lki| lki.object))
        .ok_or_else(|| format!("missing battlefield appearance for {id:?}"))
}

impl HistoryFold {
    fn apply(&mut self, game: &Game, event: &GameEvent) -> Result<(), String> {
        let history = &mut self.turn.players;
        match *event {
            GameEvent::TurnStarted {
                player,
                turn_number,
            } => {
                equal("TurnStarted.turn_number", &(self.number + 1), &turn_number)?;
                if let Some(ended) = self.active.replace(player) {
                    self.completed[ended.0] += 1;
                    self.previous = Some((ended, std::mem::take(&mut self.turn)));
                    self.damage_pairs = DamageHistory::default();
                    self.combat_hits.clear();
                    self.took_damage.clear();
                    self.attacks.clear();
                    self.counters_put.clear();
                    self.graveyard.clear();
                    self.entered.clear();
                }
                self.number = turn_number;
                self.step = None;
                self.active_drew = false;
            }
            GameEvent::StepStarted { step } => {
                let active = self.active.ok_or("StepStarted before TurnStarted")?;
                self.step = Some(step);
                // Extra-turn instructions may run after TurnStarted but before
                // the untap StepStarted. Their draws belong to that untap.
                if step != StepKind::Untap {
                    self.active_drew = false;
                }
                match step {
                    StepKind::BeginningOfCombat => history[active.0].combat_phases += 1,
                    StepKind::End => history[active.0].end_steps += 1,
                    _ => {}
                }
            }
            GameEvent::DayNightChanged { from, to } => {
                equal("DayNightChanged.from", &self.day_night, &from)?;
                if from == Some(to) {
                    return Err("no-op DayNightChanged".into());
                }
                self.day_night = Some(to);
            }
            GameEvent::CardDrawn {
                player,
                nth_this_turn,
            } => {
                let draws = &mut history[player.0].cards_drawn;
                *draws += 1;
                equal("CardDrawn.nth_this_turn", draws, &nth_this_turn)?;
                self.active_drew |= player == self.active.unwrap_or(PlayerId(0));
            }
            GameEvent::LifeChanged {
                player,
                old,
                new,
                gain_ordinal,
            } => {
                if new == old {
                    return Err("no-op LifeChanged".into());
                }
                if let Some(expected) = self.life[player.0] {
                    equal("LifeChanged.old", &expected, &old)?;
                }
                self.life[player.0] = Some(new);
                let history = &mut history[player.0];
                let expected = if new > old {
                    history.life_gained += new.abs_diff(old);
                    history.life_gains += 1;
                    u32::from(history.life_gains)
                } else {
                    history.life_lost += old.abs_diff(new);
                    0
                };
                equal("LifeChanged.gain_ordinal", &expected, &gain_ordinal)?;
            }
            GameEvent::SpellCast {
                caster,
                object_id,
                spend_before,
                spend_after,
                ..
            } => {
                let (profile, spent, outside_hand) = game
                    .spell_on_stack(object_id)
                    .map(|spell| {
                        (
                            spell.profile,
                            spell.spent.total(),
                            spell.cast_from != Some(ZoneType::Hand),
                        )
                    })
                    .or_else(|| {
                        game.state.spell_lki.get(&object_id).map(|spell| {
                            (
                                spell.profile,
                                spell.spent.total(),
                                spell.cast_from != Some(ZoneType::Hand),
                            )
                        })
                    })
                    .ok_or_else(|| format!("missing cast spell {object_id:?}"))?;
                let running = &mut history[caster.0].mana_spent_casting;
                equal("SpellCast.spend_before", running, &spend_before)?;
                *running = running.saturating_add(u32::from(spent));
                equal("SpellCast.spend_after", running, &spend_after)?;
                history[caster.0].plays_outside_hand += u16::from(outside_hand);
                let ordinal = self.turn.casts.iter().map(Vec::len).sum::<usize>() as u16;
                self.turn.casts[caster.0].push(RecordedCast {
                    object: object_id,
                    profile,
                    outside_hand,
                    ordinal,
                });
            }
            GameEvent::LandPlayed { player, from, .. } => {
                history[player.0].plays_outside_hand += u16::from(from != Some(ZoneType::Hand));
            }
            GameEvent::CardMoved {
                object_id,
                departed,
                from,
                to,
                controller,
                discarded,
                ..
            } => {
                let left = from == Some(ZoneType::Battlefield);
                let mut partner = None;
                if left {
                    let lki = departed
                        .and_then(|object| game.state.object_lki.get(object))
                        .ok_or_else(|| format!("missing battlefield departure {departed:?}"))?;
                    equal(
                        "CardMoved.departure controller",
                        &lki.controller,
                        &controller,
                    )?;
                    let history = &mut history[lki.controller.0];
                    history.permanents_left += 1;
                    history.nonland_permanents_left += u16::from(!lki.was_land());
                    history.creatures_died +=
                        u16::from(lki.was_creature() && to == ZoneType::Graveyard);
                    partner = lki.meld_partner;
                }
                self.turn.entry_seen[controller.0] |= to == ZoneType::Battlefield;
                if to == ZoneType::Battlefield {
                    self.entered.push((object_id, controller));
                }
                history[controller.0].cards_discarded += u16::from(discarded);
                if from.is_none()
                    && to == ZoneType::Battlefield
                    // Only a token has no physical card behind it.
                    && game.state.card_of(object_id).is_none()
                {
                    history[controller.0].tokens_created += 1;
                }
                // Graveyards and exile hold a card for its owner (CR 400.3),
                // whoever controlled it on the way.
                let card = &game.state.objects[object_id.slot()];
                let owner = card.owner;
                if card.is_card() && from.is_some_and(|zone| zone != to) {
                    history[owner.0].cards_left_graveyard +=
                        u16::from(from == Some(ZoneType::Graveyard));
                    history[owner.0].cards_put_into_exile += u16::from(to == ZoneType::Exile);
                }
                history[owner.0].permanents_returned_to_hand +=
                    u16::from(left && to == ZoneType::Hand);
                if to == ZoneType::Graveyard {
                    self.graveyard.push((
                        object_id,
                        GraveyardArrival::from_move(from, discarded),
                        partner,
                    ));
                    if from == Some(ZoneType::Library) {
                        history[owner.0].cards_from_library_to_graveyard += 1;
                    }
                }
            }
            GameEvent::DamageDealt {
                source,
                ref target,
                amount,
                combat,
            } => {
                if amount == 0 {
                    return Err("zero DamageDealt".into());
                }
                if let Some(source) = source.filter(|_| combat) {
                    self.dealt_combat.insert(source);
                }
                match *target {
                    DamageTarget::Player(player) if combat => {
                        history[player.0].combat_damage_taken += amount;
                        if let Some(source) = source {
                            self.combat_hits.push((player, source));
                        }
                    }
                    DamageTarget::Player(player) => {
                        history[player.0].noncombat_damage_taken += amount
                    }
                    DamageTarget::Permanent(target) => {
                        self.took_damage.insert(target);
                        if let Some(source) = source {
                            self.damage_pairs
                                .record(source, permanent_object(game, target)?);
                        }
                    }
                }
            }
            GameEvent::AttackersDeclared {
                player,
                ref attackers,
                total_power,
                earlier_max_power,
                ..
            } => {
                let history = &mut history[player.0];
                history.attacked |= !attackers.is_empty();
                equal(
                    "AttackersDeclared.earlier_max_power",
                    &history.max_attack_batch_power,
                    &earlier_max_power,
                )?;
                history.max_attack_batch_power = history.max_attack_batch_power.max(total_power);
                for &permanent in attackers {
                    *self
                        .attacks
                        .entry(permanent_object(game, permanent)?)
                        .or_default() += 1;
                }
            }
            GameEvent::CountersPut {
                permanent,
                kind,
                count,
                by,
                ..
            } => {
                if count <= 0 {
                    return Err(format!("non-positive CountersPut: {count}"));
                }
                if kind == CounterKind::PlusOnePlusOne {
                    self.turn.plus_one_counters[by.0] += count as u32;
                }
                self.turn.counters[by.0] += count as u32;
                self.counters_put
                    .insert((permanent_object(game, permanent)?, by, kind));
            }
            GameEvent::PermanentSacrificed { controller, .. } => {
                history[controller.0].permanents_sacrificed += 1
            }
            GameEvent::LoyaltyAbilityActivated { player, .. } => {
                history[player.0].loyalty_abilities_activated += 1
            }
            GameEvent::Bent { player, kind } => history[player.0].bent |= kind as u8,
            GameEvent::Scried { player } => history[player.0].scried = true,
            GameEvent::Surveilled { player } => history[player.0].surveilled = true,
            GameEvent::LibrarySearched { player } => history[player.0].searched_library = true,
            GameEvent::Proliferated { player } => history[player.0].proliferated = true,
            GameEvent::FacedDilemma { player } => history[player.0].dilemmas_faced += 1,
            GameEvent::CoinFlipped { player, .. } => history[player.0].flipped_coin = true,
            _ => {}
        }
        Ok(())
    }

    fn compare(&self, game: &Game) -> Result<(), String> {
        let turn = &game.state.turn;
        let active = self.active.unwrap_or(PlayerId(0));
        equal("turn.active_player", &active, &turn.active_player)?;
        equal("turn.turn_number", &self.number, &turn.turn_number)?;
        equal(
            "turn.turns_completed",
            &self.completed,
            &turn.turns_completed,
        )?;
        equal("turn.day_night", &self.day_night, &turn.day_night)?;
        equal(
            "turn.active_drew_this_step",
            &self.active_drew,
            &turn.active_drew_this_step,
        )?;
        equal("player.life", &self.life, &life_totals(game).map(Some))?;
        self.turn
            .compare(&turn.history, &turn.casts.this_turn)
            .map_err(|error| format!("ThisTurn.{error}"))?;
        match (&self.previous, &turn.casts.previous) {
            (Some((active, expected)), Some(actual)) => {
                equal("LastTurn.active_player", active, &actual.active_player)?;
                expected
                    .compare(&actual.history, &actual.casts)
                    .map_err(|error| format!("LastTurn.{error}"))?;
            }
            (None, None) => {}
            _ => return Err("LastTurn presence does not match TurnStarted history".into()),
        }
        equal("turn.damage_pairs", &self.damage_pairs, &turn.damage_pairs)?;
        let attacks: Vec<_> = self
            .attacks
            .iter()
            .map(|(&object, &count)| (object, count))
            .collect();
        equal(
            "turn.attacks_this_turn",
            attacks.as_slice(),
            turn.attacks_this_turn.as_slice(),
        )?;
        let counters_put: Vec<_> = self.counters_put.iter().copied().collect();
        equal(
            "turn.counters_put_this_turn",
            counters_put.as_slice(),
            turn.counters_put_this_turn.as_slice(),
        )?;
        self.compare_combat_hits(game, &turn.combat_hit_sources)?;
        self.compare_graveyard(&turn.graveyard_arrivals)?;
        equal(
            "turn.entered_this_turn",
            self.entered.as_slice(),
            turn.entered_this_turn.as_slice(),
        )?;
        let after_cleanup =
            self.step == Some(StepKind::Cleanup) && turn.turn_based_actions_complete;
        for (slot, permanent) in game.state.permanents.iter().enumerate() {
            let Some(permanent) = permanent else { continue };
            let at_slot = |error| format!("permanent {slot}: {error}");
            let observed = permanent.history;
            equal(
                "history.dealt_combat",
                &self.dealt_combat.contains(&permanent.object),
                &observed.dealt_combat(),
            )
            .map_err(at_slot)?;
            if !after_cleanup {
                equal(
                    "history.taken_this_turn",
                    &self.took_damage.contains(&PermanentId(slot)),
                    &observed.taken_this_turn(),
                )
                .map_err(at_slot)?;
            }
        }
        Ok(())
    }

    fn compare_combat_hits(&self, game: &Game, actual: &[CombatHitSource]) -> Result<(), String> {
        // Damage events have exact identities, but not the characteristics
        // at the hit. A source may therefore contribute multiple different
        // snapshots. First occurrences must agree exactly, and every extra
        // snapshot must match another hit in ledger order.
        let distinct = |hits: &[(PlayerId, ObjectId)]| {
            let mut seen = HashSet::new();
            hits.iter()
                .copied()
                .filter(|hit| seen.insert(*hit))
                .collect::<Vec<_>>()
        };
        let projected: Vec<_> = actual
            .iter()
            .map(|hit| (hit.player, hit.source.object))
            .collect();
        equal(
            "turn.combat_hit_sources identities",
            &distinct(&self.combat_hits),
            &distinct(&projected),
        )?;
        let mut events = self.combat_hits.iter();
        for (i, (hit, projected)) in actual.iter().zip(projected).enumerate() {
            if !events.any(|event| *event == projected)
                || actual[..i].contains(hit)
                || permanent_object(game, hit.source.permanent)? != hit.source.object
            {
                return Err(format!(
                    "turn.combat_hit_sources: unmatched snapshot {i} for {projected:?}"
                ));
            }
        }
        Ok(())
    }

    fn compare_graveyard(&self, actual: &[(ObjectId, GraveyardArrival)]) -> Result<(), String> {
        let mut actual = actual.iter().copied();
        for &(object, origin, meld_partner) in &self.graveyard {
            equal(
                "turn.graveyard_arrivals",
                &Some((object, origin)),
                &actual.next(),
            )?;
            if let Some(partner) = meld_partner {
                // The meld partner has no ledger move of its own (CR 713.8).
                if !actual.next().is_some_and(|(arrival, origin)| {
                    origin == GraveyardArrival::Battlefield
                        && arrival.slot() == partner.slot()
                        && partner.generation().checked_add(1) == Some(arrival.generation())
                }) {
                    return Err(format!(
                        "turn.graveyard_arrivals: missing successor of meld partner {partner:?}"
                    ));
                }
            }
        }
        equal("turn.graveyard_arrivals extra entry", &None, &actual.next())
    }
}

impl TurnHistory {
    fn compare(
        &self,
        history: &[PlayerTurnHistory; 2],
        casts: &[Vec<RecordedCast>; 2],
    ) -> Result<(), String> {
        for (seat, mut actual) in history.iter().copied().enumerate() {
            // Exhaustive so a new field has to choose ledger-backed,
            // bound-only (event-time types absent), or not in the ledger.
            let PlayerTurnHistory {
                attacked: _,
                permanents_sacrificed: _,
                cards_drawn: _,
                bent: _,
                life_lost: _,
                life_gains: _,
                mana_spent_casting: _,
                life_gained: _,
                creatures_died: _,
                permanents_left: _,
                nonland_permanents_left: _,
                loyalty_abilities_activated: _,
                cards_discarded: _,
                cards_from_library_to_graveyard: _,
                scried: _,
                surveilled: _,
                searched_library: _,
                noncombat_damage_taken: _,
                proliferated: _,
                combat_damage_taken: _,
                max_attack_batch_power: _,
                combat_phases: _,
                end_steps: _,
                flipped_coin: _,
                plays_outside_hand: _,
                cards_left_graveyard: _,
                cards_put_into_exile: _,
                tokens_created: _,
                dilemmas_faced: _,
                permanents_returned_to_hand: _,
                // Bound-only.
                land_entered,
                plus_one_counters_put_on_creatures,
                counters_put_on_creatures,
                // Not in the ledger. Neither are TurnState's crewed_this_turn and lands_played.
                speed_trigger_fired: _,
                warped_this_turn: _,
                exhaust_abilities_activated: _,
                equip_abilities_activated: _,
            } = actual;
            if land_entered && !self.entry_seen[seat] {
                return Err(format!(
                    "history[{seat}].land_entered without a battlefield entry"
                ));
            }
            if plus_one_counters_put_on_creatures > self.plus_one_counters[seat] {
                return Err(format!(
                    "history[{seat}].plus_one_counters_put_on_creatures exceeds ledger placements"
                ));
            }
            if counters_put_on_creatures > self.counters[seat] {
                return Err(format!(
                    "history[{seat}].counters_put_on_creatures exceeds ledger placements"
                ));
            }
            actual.land_entered = false;
            actual.counters_put_on_creatures = 0;
            actual.plus_one_counters_put_on_creatures = 0;
            actual.warped_this_turn = false;
            actual.exhaust_abilities_activated = 0;
            actual.equip_abilities_activated = 0;
            equal(&format!("history[{seat}]"), &self.players[seat], &actual)?;
        }
        equal("casts", &self.casts, casts)
    }
}

pub(super) fn check_history_views(game: &Game, baseline: &LifeBaseline) -> Result<(), String> {
    let mut folded = HistoryFold::default();
    for (index, event) in game.state.events.iter().enumerate() {
        if index == baseline.events {
            folded.life = baseline.life.map(Some);
        }
        folded
            .apply(game, event)
            .map_err(|error| format!("differential history: event {index}: {error}"))?;
    }
    if game.state.events.len() < baseline.events {
        return Err("differential history: ledger truncated since setup".into());
    }
    if game.state.events.len() == baseline.events {
        folded.life = baseline.life.map(Some);
    }
    folded
        .compare(game)
        .map_err(|error| format!("differential history: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agent::action::Action,
        flow::{
            proposed_event::{
                DiscardCause, EventBinding, ProposedDamageTarget, ProposedEvent, ZoneEntry,
            },
            state_edit::GameStateEdit,
        },
        state::{card::SpellProfile, player::PlayerConfig},
    };

    fn board() -> (Game, LifeBaseline) {
        let decks = [("one", "Youthful Knight"), ("two", "Llanowar Elves")]
            .into_iter()
            .map(|(name, creature)| {
                PlayerConfig::new(name, [("Forest".into(), 24), (creature.into(), 2)].into())
            })
            .collect::<Vec<_>>();
        let mut game = Game::new(decks, 24301, true);
        check_history_views(&game, &LifeBaseline::capture(&game)).unwrap();
        game.keep_opening_hands();
        let mut edits = vec![GameStateEdit::SetLife {
            player: 0,
            life: 13,
        }];
        edits.extend(
            ["Youthful Knight", "Llanowar Elves"]
                .into_iter()
                .enumerate()
                .map(|(player, name)| GameStateEdit::MoveToBattlefield {
                    player,
                    name: name.into(),
                    zone: None,
                    controller: None,
                    ready: true,
                    tapped: false,
                    attached_to: None,
                }),
        );
        game.edit_game_state(&edits).unwrap();
        let baseline = LifeBaseline::capture(&game);
        (game, baseline)
    }

    #[test]
    fn exiling_a_stolen_permanent_counts_for_its_owner() {
        let (mut game, _) = board();
        game.edit_game_state(&[GameStateEdit::MoveToBattlefield {
            player: 1,
            name: "Llanowar Elves".into(),
            zone: None,
            controller: Some(0),
            ready: true,
            tapped: false,
            attached_to: None,
        }])
        .unwrap();
        let baseline = LifeBaseline::capture(&game);
        let stolen = game
            .state
            .permanents
            .iter()
            .flatten()
            .find(|permanent| {
                permanent.controller == PlayerId(0)
                    && game.state.objects[permanent.object.slot()].owner == PlayerId(1)
            })
            .unwrap()
            .object;
        game.move_object(stolen, ZoneType::Exile);
        assert_eq!(game.state.turn.history[1].cards_put_into_exile, 1);
        check_history_views(&game, &baseline).unwrap();
    }

    #[test]
    fn taking_an_opponents_graveyard_card_counts_for_its_owner() {
        let (mut game, _) = board();
        let elves = game.state.permanents[PermanentId(1)]
            .as_ref()
            .unwrap()
            .object;
        let buried = game.move_object(elves, ZoneType::Graveyard);
        let baseline = LifeBaseline::capture(&game);
        let appearance = game.latest_appearance(buried).unwrap();
        let entry = ZoneEntry {
            controller: Some(PlayerId(0)),
            ..Default::default()
        };
        assert!(game
            .move_object_with_entry(appearance, ZoneType::Battlefield, entry)
            .is_some());
        assert_eq!(game.state.turn.history[1].cards_left_graveyard, 1);
        check_history_views(&game, &baseline).unwrap();
    }

    fn mismatch(game: &Game, baseline: &LifeBaseline, expected: &str) {
        let error = check_history_views(game, baseline).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }

    #[test]
    fn rejects_history_and_materialized_view_drift() {
        let (mut game, baseline) = board();
        let source = game.state.permanents[PermanentId(0)]
            .as_ref()
            .unwrap()
            .object;
        let target = game.state.permanents[PermanentId(1)]
            .as_ref()
            .unwrap()
            .object;
        assert!(game.change_life(PlayerId(0), 2));
        game.draw_cards(PlayerId(0), 1);
        let player = PlayerId(0);
        let hand_card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let discard =
            game.discard_batch(EventBinding::None, DiscardCause::Cost(player), [hand_card]);
        assert!(game.complete_immediate_batch(discard)[0].committed);
        game.set_day_night(DayNight::Day);
        for target in [
            ProposedDamageTarget::Object(target),
            ProposedDamageTarget::Player(PlayerId(1)),
        ] {
            assert!(game.apply_immediate_event(ProposedEvent::Damage {
                source: Some(source),
                target,
                amount: 1,
                combat: true,
            }));
        }
        check_history_views(&game, &baseline).unwrap();

        let faults: [(&str, fn(&mut Game)); _] = [
            ("turn_number", |g| g.state.turn.turn_number += 1),
            ("active_player", |g| {
                g.state.turn.active_player = PlayerId(1)
            }),
            ("turns_completed", |g| g.state.turn.turns_completed[0] += 1),
            ("day_night", |g| g.state.turn.day_night = None),
            ("active_drew_this_step", |g| {
                g.state.turn.active_drew_this_step = false
            }),
            ("player.life", |g| g.state.players[0].life += 1),
            ("ThisTurn.history[0]", |g| {
                g.state.turn.history[0].life_gains += 1
            }),
            ("land_entered", |g| {
                g.state.turn.history[0].land_entered = true
            }),
            ("counters_put_on_creatures", |g| {
                g.state.turn.history[0].counters_put_on_creatures = 1
            }),
            ("plus_one_counters_put_on_creatures", |g| {
                g.state.turn.history[0].plus_one_counters_put_on_creatures = 1
            }),
            ("ThisTurn.casts", |g| {
                let object = g.state.permanents[PermanentId(0)].as_ref().unwrap().object;
                std::sync::Arc::make_mut(&mut g.state.turn.casts).this_turn[0].push(RecordedCast {
                    object,
                    profile: SpellProfile::Front,
                    outside_hand: false,
                    ordinal: 0,
                });
            }),
            ("turn.damage_pairs", |g| {
                g.state.turn.damage_pairs = DamageHistory::default()
            }),
            ("turn.combat_hit_sources", |g| {
                g.state.turn.combat_hit_sources.clear()
            }),
            ("turn.attacks_this_turn", |g| {
                let object = g.state.permanents[PermanentId(0)].as_ref().unwrap().object;
                g.state.turn.attacks_this_turn.push((object, 1));
            }),
            ("turn.counters_put_this_turn", |g| {
                let object = g.state.permanents[PermanentId(0)].as_ref().unwrap().object;
                g.state
                    .turn
                    .counters_put_this_turn
                    .push((object, PlayerId(0), CounterKind::Lore));
            }),
            ("turn.entered_this_turn", |g| {
                let object = g.state.permanents[PermanentId(0)].as_ref().unwrap().object;
                g.state.turn.entered_this_turn.push((object, PlayerId(0)));
            }),
            ("turn.graveyard_arrivals", |g| {
                let object = g.state.permanents[PermanentId(0)].as_ref().unwrap().object;
                g.state
                    .turn
                    .record_graveyard_arrival(object, GraveyardArrival::Battlefield);
            }),
            ("turn.graveyard_arrivals", |g| {
                let (_, origin) = g
                    .state
                    .turn
                    .graveyard_arrivals
                    .make_mut()
                    .iter_mut()
                    .find(|(_, origin)| *origin == GraveyardArrival::Discarded)
                    .unwrap();
                *origin = GraveyardArrival::Other;
            }),
            ("history.dealt_combat", |g| {
                g.state.permanents[PermanentId(0)].as_mut().unwrap().history = Default::default();
            }),
            ("history.taken_this_turn", |g| {
                g.state.permanents[PermanentId(1)].as_mut().unwrap().history = Default::default();
            }),
        ];
        for (expected, fault) in faults {
            let mut altered = game.clone();
            fault(&mut altered);
            mismatch(&altered, &baseline, expected);
        }

        // The pair and the recipient's damage flag were both resolved by
        // battlefield slot. A later move must not substitute its new object.
        assert!(game.apply_immediate_event(ProposedEvent::destroy(target)));
        assert!(game.state.object_lki.get(target).is_some());
        check_history_views(&game, &baseline).unwrap();
    }

    #[test]
    fn rejects_ledger_faults_before_comparing_the_views() {
        let (mut game, baseline) = board();
        assert!(game.change_life(PlayerId(0), 1));
        game.draw_cards(PlayerId(0), 1);
        game.set_day_night(DayNight::Day);
        let player = PlayerId(0);
        for (event, error) in [
            (
                GameEvent::LifeChanged {
                    player,
                    old: 14,
                    new: 14,
                    gain_ordinal: 0,
                },
                "no-op LifeChanged",
            ),
            (
                GameEvent::LifeChanged {
                    player,
                    old: 13,
                    new: 15,
                    gain_ordinal: 2,
                },
                "LifeChanged.old",
            ),
            (
                GameEvent::LifeChanged {
                    player,
                    old: 14,
                    new: 15,
                    gain_ordinal: 1,
                },
                "LifeChanged.gain_ordinal",
            ),
            (
                GameEvent::CardDrawn {
                    player,
                    nth_this_turn: 1,
                },
                "CardDrawn.nth_this_turn",
            ),
            (
                GameEvent::DamageDealt {
                    source: None,
                    target: DamageTarget::Player(player),
                    amount: 0,
                    combat: false,
                },
                "zero DamageDealt",
            ),
            (
                GameEvent::DayNightChanged {
                    from: Some(DayNight::Day),
                    to: DayNight::Day,
                },
                "no-op DayNightChanged",
            ),
            (
                GameEvent::CountersPut {
                    permanent: PermanentId(0),
                    kind: CounterKind::Lore,
                    count: 0,
                    total: 0,
                    by: player,
                    trained: false,
                    first_this_turn: false,
                },
                "non-positive CountersPut",
            ),
            (
                GameEvent::AttackersDeclared {
                    player,
                    attackers: vec![PermanentId(0)],
                    permanent_defenders: None,
                    total_power: 1,
                    earlier_max_power: 1,
                },
                "AttackersDeclared.earlier_max_power",
            ),
        ] {
            let mut altered = game.clone();
            altered.state.events.push(event);
            mismatch(&altered, &baseline, error);
        }
    }

    #[test]
    fn checks_previous_turn_after_current_turn_resets() {
        let (mut game, baseline) = board();
        assert!(game.change_life(PlayerId(0), -2));
        for _ in 0..24 {
            if game.state.turn.turn_number > 1 {
                break;
            }
            let pass = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        Action::PassPriority { .. } | Action::DeclareAttacker { attack: None, .. }
                    )
                })
                .expect("the fixture can advance without attacking");
            game.step(pass).unwrap();
            check_history_views(&game, &baseline).unwrap();
        }
        assert_eq!(game.state.turn.turn_number, 2);
        let previous = std::sync::Arc::make_mut(&mut game.state.turn.casts)
            .previous
            .as_mut()
            .unwrap();
        std::sync::Arc::make_mut(previous).history[0].life_lost = 0;
        mismatch(&game, &baseline, "LastTurn.history[0]");
    }

    #[test]
    fn draws_in_first_strike_damage_do_not_carry_into_regular_damage() {
        let (mut game, baseline) = board();
        // Give the active player a mana source and enable priority floats so
        // both combat-damage steps keep a live priority window under skipping.
        game.edit_game_state(&[GameStateEdit::MoveToBattlefield {
            player: 0,
            name: "Forest".into(),
            zone: None,
            controller: None,
            ready: true,
            tapped: false,
            attached_to: None,
        }])
        .unwrap();
        game.mana_floats = [crate::state::player::ManaFloats::All; 2];
        game.scenario_refresh_priority().unwrap();
        for _ in 0..32 {
            if game.visible_step() == StepKind::FirstStrikeCombatDamage {
                break;
            }
            let index = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        Action::PassPriority { .. }
                            | Action::DeclareAttacker {
                                attack: Some(_),
                                ..
                            }
                            | Action::DeclareBlocker { attacker: None, .. }
                    )
                })
                .expect("the Knight can attack unblocked");
            game.step(index).unwrap();
        }
        assert_eq!(game.visible_step(), StepKind::FirstStrikeCombatDamage);
        game.draw_cards(PlayerId(0), 1);
        assert!(game.state.turn.active_drew_this_step);
        check_history_views(&game, &baseline).unwrap();
        for _ in 0..2 {
            let pass = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| matches!(action, Action::PassPriority { .. }))
                .unwrap();
            game.step(pass).unwrap();
        }
        assert_eq!(game.visible_step(), StepKind::CombatDamage);
        check_history_views(&game, &baseline).unwrap();
    }
}
