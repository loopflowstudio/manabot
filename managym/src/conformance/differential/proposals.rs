use std::collections::BTreeSet;

use rand::{seq::IteratorRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{
    flow::{
        decision::Decision,
        game::Game,
        proposed_event::{
            BatchProgress, CounterProvenance, EventBinding, EventCause, PendingEvent,
            ProposedDamageTarget, ProposedEvent, ReplacementCandidate, ReplacementId, TokenSource,
            ZoneEntry,
        },
    },
    state::{
        card::Keyword,
        effect::{Affected, EffectDuration, Modification},
        game_object::{ObjectId, PermanentId, PlayerId},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

use super::{super::checkpoint, equal};

pub(in crate::conformance) fn check_sampled_proposals(
    game: &Game,
    seed: u64,
    commands: usize,
) -> Result<(), String> {
    let context = |kind, error| format!("differential {kind} after {commands} commands: {error}");
    check_noop_write_silence(game).map_err(|error| context("no-op", error))?;
    check_replacements(game, seed).map_err(|error| context("replacement", error))?;
    Ok(())
}

fn damage(
    source: Option<ObjectId>,
    target: ProposedDamageTarget,
    amount: i32,
    combat: bool,
) -> ProposedEvent {
    ProposedEvent::Damage {
        source,
        target,
        amount,
        combat,
    }
}

fn life_change(player: PlayerId, delta: i32) -> ProposedEvent {
    ProposedEvent::LifeChange {
        player,
        delta,
        lifelink: None,
    }
}

fn mill(player: PlayerId, count: i32) -> ProposedEvent {
    ProposedEvent::Mill { player, count }
}

fn player_counters(player: PlayerId, delta: i32) -> ProposedEvent {
    ProposedEvent::PlayerCounterChange {
        player,
        kind: CounterKind::Poison,
        delta,
        by: None,
    }
}

fn tokens(controller: PlayerId, count: i32) -> ProposedEvent {
    ProposedEvent::CreateTokens {
        definition: Box::new(TokenSource::Registered {
            key: "token.soldier".into(),
            base_pt: None,
        }),
        controller,
        count,
        added: None,
        entry: ZoneEntry::default(),
    }
}

fn live_permanents(game: &Game) -> impl Iterator<Item = (PermanentId, ObjectId)> + '_ {
    game.state
        .permanents
        .iter()
        .enumerate()
        .filter_map(|(slot, row)| Some((PermanentId(slot), row.as_ref()?.object)))
        .filter(|(id, _)| !game.is_phased_out(*id))
}

fn settled_probe_clone(game: &Game) -> Game {
    let mut branch = game.clone();
    // Quiet setup edits can leave day/night and state triggers to reconcile.
    // An empty event batch settles them too, so do it before the baseline.
    branch.process_game_events();
    branch.settle_event_boundary();
    branch
}

fn silent(game: &mut Game, name: &str, write: impl FnOnce(&mut Game)) -> Result<(), String> {
    let before = checkpoint(game)?;
    write(game);
    equal(name, &before, &checkpoint(game)?)
}

/// Check legal no-ops against the whole checkpoint. The returned names are
/// the cases actually exercised on this clone, not cases skipped by setup.
fn check_noop_write_silence(game: &Game) -> Result<BTreeSet<&'static str>, String> {
    let mut game = settled_probe_clone(game);
    let mut checked = BTreeSet::new();
    macro_rules! check {
        ($name:expr, $write:expr) => {{
            silent(&mut game, $name, $write)?;
            checked.insert($name);
        }};
    }

    let player = game.active_player();
    check!("zero life change", |g| {
        g.change_life(player, 0);
    });
    for (name, event) in [
        ("zero player counters", player_counters(player, 0)),
        (
            "zero damage",
            damage(None, ProposedDamageTarget::Player(player), 0, false),
        ),
        ("zero tokens", tokens(player, 0)),
        ("zero mill", mill(player, 0)),
    ] {
        check!(name, |g| {
            g.apply_immediate_event(event);
        });
    }
    if let Some((object, zone)) = [ZoneType::Battlefield, ZoneType::Hand, ZoneType::Library]
        .into_iter()
        .find_map(|zone| {
            [player, game.non_active_player()]
                .into_iter()
                .find_map(|holder| {
                    game.state
                        .zones
                        .zone_objects(zone, holder)
                        .iter()
                        .next()
                        .map(|&object| (object, zone))
                })
        })
    {
        let event = game.zone_move_proposal(object, zone, ZoneEntry::default());
        check!("same-zone move", |g| {
            g.apply_immediate_event(event);
        });
    }
    if let Some(day_night) = game.state.turn.day_night {
        check!("same day/night", |g| g.set_day_night(day_night));
    }

    let permanent = live_permanents(&game).next();
    if let Some((id, _)) = permanent {
        let row = game.state.permanents[id].as_mut().unwrap();
        row.tapped = true;
        check!("tap already tapped", |g| {
            g.tap_permanent(id, false);
        });

        let row = game.state.permanents[id].as_mut().unwrap();
        row.tapped = false;
        check!("untap already untapped", |g| {
            g.untap_permanent(id);
        });
        game.state.permanents[id]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::Stun, 1);
        check!("untap untapped with stun", |g| {
            g.untap_permanent(id);
        });

        let kind = CounterKind::Time;
        let row = game.state.permanents[id].as_mut().unwrap();
        row.change_counters(kind, -row.counter_count(kind));
        check!("zero permanent counters", |g| {
            g.change_counters(id, kind, 0);
        });
        check!("remove absent counters", |g| {
            g.change_counters(id, kind, -1);
        });
    }

    Ok(checked)
}

/// Nonzero counts distinguish a successful check from a missing setup.
#[derive(Debug, Default)]
struct ReplacementChecks {
    proposals: BTreeSet<&'static str>,
    candidates: usize,
    applied: usize,
    choices: usize,
    prohibitions: BTreeSet<&'static str>,
}

fn unique_ids(ids: impl IntoIterator<Item = ReplacementId>, kind: &str) -> Result<(), String> {
    let mut seen = Vec::new();
    for id in ids {
        if seen.contains(&id) {
            return Err(format!("duplicate {kind} replacement {id:?}"));
        }
        seen.push(id);
    }
    Ok(())
}

fn audit_round(pending: &PendingEvent, raw: &[ReplacementCandidate]) -> Result<(), String> {
    unique_ids(raw.iter().map(|c| c.identity), "candidate")?;
    unique_ids(pending.applied.iter().copied(), "applied")
}

fn audit_proposal(
    game: &Game,
    name: &'static str,
    event: ProposedEvent,
    rng: &mut ChaCha8Rng,
    checked: &mut ReplacementChecks,
) -> Result<(), String> {
    const MAX_ROUNDS: usize = 1024;

    let mut game = game.clone();
    let mut batch = game.event_batch(EventBinding::None, [event]);
    if batch.events.is_empty() {
        return Ok(());
    }
    checked.proposals.insert(name);
    let mut fault = None;
    let mut rounds = 0;
    // Inspect the real replacement loop, including singleton effects that
    // never produce a decision. Do not commit these exploratory proposals.
    loop {
        let question = game.member_question(
            0,
            &mut batch.events[0],
            &batch.binding,
            None,
            &[],
            |pending, raw| {
                rounds += 1;
                checked.candidates += raw.len();
                fault = if rounds > MAX_ROUNDS {
                    Some(format!("exceeded {MAX_ROUNDS} replacement rounds"))
                } else {
                    audit_round(pending, raw).err()
                };
                fault.is_none()
            },
        );
        let pending = &batch.events[0];
        if let Some(error) = fault {
            return Err(format!("{name} at {:?}: {error}", pending.event));
        }
        unique_ids(pending.applied.iter().copied(), "applied")?;
        match question.map(|q| q.decision) {
            Some(Decision::OrderReplacement { candidates, .. }) => {
                for candidate in &candidates {
                    if pending.applied.contains(&candidate.identity) {
                        return Err(format!(
                            "{name} offered applied replacement {:?}",
                            candidate.identity
                        ));
                    }
                }
                checked.choices += 1;
                game.choose_replacement(
                    &mut batch,
                    &candidates[rng.gen_range(0..candidates.len())],
                );
            }
            Some(Decision::EnterAsCopy {
                candidates,
                replacement_index,
                ..
            }) => {
                checked.choices += 1;
                let choice = rng.gen_range(0..=candidates.len());
                game.choose_entry_copy(
                    &mut batch,
                    replacement_index,
                    candidates.get(choice).copied(),
                );
            }
            // A choice unrelated to replacements belongs to the real caller.
            _ => break,
        }
    }
    checked.applied += batch.events[0].applied.len();
    Ok(())
}

fn prohibited(game: &mut Game, name: &str, event: ProposedEvent) -> Result<(), String> {
    let before = checkpoint(game)?;
    let mut batch = game.event_batch(EventBinding::None, [event]);
    let BatchProgress::Complete { results, followups } = game.advance_event_batch(&mut batch, None)
    else {
        return Err(format!("{name}: prohibited event asked a question"));
    };
    if results.iter().any(|r| r.committed)
        || !followups.is_empty()
        || batch.events.iter().any(|event| !event.applied.is_empty())
    {
        return Err(format!(
            "{name}: prohibited event committed or applied a replacement"
        ));
    }
    equal(name, &before, &checkpoint(game)?)
}

/// Exercise live-board candidate discovery, filtering, and player choices
/// on clones. The seed only drives probe selection, never the engine RNG.
fn check_replacements(game: &Game, seed: u64) -> Result<ReplacementChecks, String> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let player = PlayerId(rng.gen_range(0..2));
    let sample = live_permanents(game).choose(&mut rng);
    let source = live_permanents(game)
        .choose(&mut rng)
        .map(|(_, object)| object);
    let card = [ZoneType::Hand, ZoneType::Library]
        .into_iter()
        .flat_map(|zone| game.state.zones.zone_objects(zone, player).iter().copied())
        .choose(&mut rng);
    let mut checked = ReplacementChecks::default();
    for (name, event) in [
        (
            "Damage to player",
            damage(source, ProposedDamageTarget::Player(player), 2, rng.gen()),
        ),
        ("LifeChange", life_change(player, 1)),
        ("PlayerCounterChange", player_counters(player, 1)),
        ("CreateTokens", tokens(player, 1)),
        ("Mill", mill(player, 1)),
        (
            "Draw",
            ProposedEvent::Draw {
                player,
                draw_step: false,
            },
        ),
    ] {
        audit_proposal(game, name, event, &mut rng, &mut checked)?;
    }
    if let Some((_, target)) = sample {
        for (name, event) in [
            (
                "Damage to permanent",
                damage(source, ProposedDamageTarget::Object(target), 2, rng.gen()),
            ),
            ("Destroy", ProposedEvent::destroy(target)),
            ("Sacrifice", ProposedEvent::Sacrifice { target }),
            (
                "CounterChange",
                ProposedEvent::CounterChange {
                    provenance: CounterProvenance::new(EventCause::Effect),
                    target,
                    kind: CounterKind::PlusOnePlusOne,
                    delta: 1,
                    by: Some(player),
                },
            ),
        ] {
            audit_proposal(game, name, event, &mut rng, &mut checked)?;
        }
    }
    if let Some(card) = card {
        for (name, to) in [
            ("ZoneMove", ZoneType::Graveyard),
            ("Enter battlefield", ZoneType::Battlefield),
        ] {
            let event = game.zone_move_proposal(card, to, ZoneEntry::default());
            audit_proposal(game, name, event, &mut rng, &mut checked)?;
        }
    }

    let mut branch = settled_probe_clone(game);
    branch.apply_continuous(
        None,
        player,
        [Affected::Player(player)],
        Modification::LifeTotalCantChange,
        EffectDuration::EndOfTurn,
    );
    for (name, delta) in [("prohibited life gain", 1), ("prohibited life loss", -1)] {
        prohibited(&mut branch, name, life_change(player, delta))?;
        checked.prohibitions.insert(name);
    }
    let indestructible = live_permanents(&branch).find(|(id, _)| {
        branch
            .characteristics(*id)
            .keywords
            .has(Keyword::Indestructible)
    });
    if let Some((_, target)) = indestructible {
        let name = "destroy indestructible";
        prohibited(&mut branch, name, ProposedEvent::destroy(target))?;
        checked.prohibitions.insert(name);
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ability::DamageKind;
    use crate::{
        flow::{game::CastChoices, state_edit::GameStateEdit},
        state::{
            ability::{Actor, DayNight, ObjectClause},
            card::{
                DamageRecipient, DamageSource, DamageTransform, EntryCopyScope, EntryScope,
                GraveyardMover, ReplacementEffect, ReplacementZone, StaticAbility,
            },
            player::PlayerConfig,
            predicate::CardPredicate,
        },
    };

    fn fixture() -> (Game, PermanentId, ObjectId) {
        let decks = ["one", "two"]
            .into_iter()
            .map(|name| {
                PlayerConfig::new(
                    name,
                    [
                        ("Forest".into(), 20),
                        ("Gray Ogre".into(), 4),
                        ("Fearful Villager".into(), 4),
                        ("Twinflame Tyrant".into(), 2),
                    ]
                    .into(),
                )
            })
            .collect::<Vec<_>>();
        let mut game = Game::new(decks, 24301, false);
        game.keep_opening_hands();
        let permanent = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let object = game.permanent_object(permanent).unwrap();
        (game, permanent, object)
    }

    fn card_in_hand(game: &mut Game, owner: PlayerId, name: &str) -> ObjectId {
        game.scenario_force_card_in_hand(owner, name).unwrap();
        game.state
            .zones
            .zone_objects(ZoneType::Hand, owner)
            .iter()
            .copied()
            .find(|&object| game.state[object].name == name)
            .unwrap()
    }

    fn death_replacements() -> [ReplacementEffect; 2] {
        [
            ReplacementZone::Exile,
            ReplacementZone::OwnerLibrary {
                end: None,
                reveal: false,
            },
        ]
        .map(|to| ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::This,
            to,
            counter: None,
        })
    }

    fn modify_counters() -> ReplacementEffect {
        ReplacementEffect::ModifyCounters {
            controlled_by: managym_state::ability::Actor::You,
            effects_only: false,
            kind: None,
            predicate: CardPredicate::default(),
            multiplier: 1,
            additional: 1,
            who: Actor::AnyPlayer,
        }
    }

    fn replacement_order(
        game: &mut Game,
        batch: &mut crate::flow::proposed_event::EventBatch,
    ) -> (PlayerId, Vec<ReplacementCandidate>) {
        let BatchProgress::Decision(decision) = game.advance_event_batch(batch, None) else {
            panic!("expected competing replacement effects");
        };
        let Decision::OrderReplacement { player, candidates } = *decision else {
            panic!("expected replacement order, got {decision:?}");
        };
        (player, candidates)
    }

    #[test]
    fn all_noop_shapes_are_exercised_with_a_counter_replacement_active() {
        let (mut game, permanent, object) = fixture();
        game.set_day_night(DayNight::Day);
        game.state[object]
            .replacement_effects
            .push(modify_counters());
        game.process_game_events();

        let before = checkpoint(&game).unwrap();
        let checked = check_noop_write_silence(&game).unwrap();
        assert_eq!(
            checked,
            BTreeSet::from([
                "zero life change",
                "zero player counters",
                "zero damage",
                "zero tokens",
                "zero mill",
                "same-zone move",
                "same day/night",
                "tap already tapped",
                "untap already untapped",
                "untap untapped with stun",
                "zero permanent counters",
                "remove absent counters",
            ])
        );
        assert_eq!(before, checkpoint(&game).unwrap());
        assert!(game.change_counters(permanent, CounterKind::Time, 1));
        assert_eq!(
            game.state.permanents[permanent]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::Time),
            2
        );
    }

    #[test]
    fn quiet_daybound_setup_is_not_a_probe_write() {
        let (mut game, _, _) = fixture();
        game.edit_game_state(&[GameStateEdit::MoveToBattlefield {
            player: 0,
            name: "Fearful Villager".into(),
            zone: None,
            controller: None,
            ready: true,
            tapped: false,
            attached_to: None,
        }])
        .unwrap();
        assert_eq!(game.state.turn.day_night, None);
        let before = checkpoint(&game).unwrap();

        check_sampled_proposals(&game, 24301, 0).unwrap();

        assert_eq!(checkpoint(&game).unwrap(), before);
    }

    #[test]
    fn silence_rejects_state_only_and_ledger_only_writes() {
        use crate::flow::event::GameEvent;
        let (mut game, _, _) = fixture();
        let state_only = silent(&mut game, "test write", |g| g.state.players[0].life += 1);
        assert!(state_only.unwrap_err().starts_with("test write"));
        let ledger_only = silent(&mut game, "test write", |g| {
            g.state.events.push(GameEvent::DayNightChanged {
                from: None,
                to: DayNight::Day,
            });
        });
        assert!(ledger_only.unwrap_err().starts_with("test write"));
    }

    #[test]
    fn prohibited_gain_and_destruction_leave_an_applicable_replacement_unused() {
        let (mut game, permanent, object) = fixture();
        let player = PlayerId(0);
        game.state[object]
            .replacement_effects
            .extend(death_replacements());
        game.state[object]
            .replacement_effects
            .push(ReplacementEffect::ModifyLifeGain {
                who: Actor::AnyPlayer,
                multiplier: 1,
                additional: 2,
            });
        let mut unblocked = game.clone();
        assert!(unblocked.change_life(player, 1));
        assert_eq!(
            unblocked.state.players[0].life,
            game.state.players[0].life + 3
        );
        let destroy = ProposedEvent::destroy(object);
        let mut batch = unblocked.event_batch(EventBinding::None, [destroy.clone()]);
        assert_eq!(replacement_order(&mut unblocked, &mut batch).1.len(), 2);

        game.state[object].statics.push(StaticAbility::PlayerHas {
            who: Actor::AnyPlayer,
            modification: Box::new(Modification::CantGainLife),
            condition: None,
        });
        game.state[object].keywords.insert(Keyword::Indestructible);
        game.process_game_events();
        prohibited(&mut game, "prohibited life gain", life_change(player, 1)).unwrap();
        assert!(game
            .characteristics(permanent)
            .keywords
            .has(Keyword::Indestructible));
        prohibited(&mut game, "destroy indestructible", destroy).unwrap();
        let checked = check_replacements(&game, 0).unwrap();
        assert_eq!(
            checked.prohibitions,
            BTreeSet::from([
                "prohibited life gain",
                "prohibited life loss",
                "destroy indestructible",
            ])
        );
    }

    #[test]
    fn sampled_proposals_see_competing_and_automatically_applied_replacements() {
        let (mut game, permanent, object) = fixture();
        game.state[object]
            .replacement_effects
            .extend(death_replacements());
        game.state[object]
            .replacement_effects
            .push(ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::This,
                kind: DamageKind::Any,
                transform: DamageTransform::Double,
            });
        game.state[object]
            .replacement_effects
            .push(modify_counters());
        assert!(game.change_counters(permanent, CounterKind::Shield, 1));
        // Removing shield counters after a prevented destroy is a real write, but
        // even one applicable graveyard replacement must stay unapplied.
        let mut branch = game.clone();
        let mut batch = branch.event_batch(EventBinding::None, [ProposedEvent::destroy(object)]);
        assert!(matches!(
            branch.advance_event_batch(&mut batch, None),
            BatchProgress::Complete { .. }
        ));
        // Only the shield counter itself replaced the destruction.
        assert_eq!(batch.events[0].applied.len(), 1);

        let before = checkpoint(&game).unwrap();
        let checked = check_replacements(&game, 1).unwrap();
        assert_eq!(
            checked.proposals,
            BTreeSet::from([
                "Damage to player",
                "Damage to permanent",
                "LifeChange",
                "PlayerCounterChange",
                "Destroy",
                "Sacrifice",
                "CreateTokens",
                "CounterChange",
                "ZoneMove",
                "Enter battlefield",
                "Draw",
                "Mill",
            ])
        );
        assert!(checked.candidates >= 4);
        assert!(checked.applied >= 3);
        assert!(checked.choices >= 2);
        assert_eq!(before, checkpoint(&game).unwrap());
    }

    #[test]
    fn audit_sees_both_doublers_before_filtering_each_round() {
        let (mut game, _, source) = fixture();
        for _ in 0..2 {
            game.scenario_force_battlefield(PlayerId(0), "Twinflame Tyrant", true)
                .unwrap();
        }
        let mut checked = ReplacementChecks::default();
        audit_proposal(
            &game,
            "Damage to player",
            damage(
                Some(source),
                ProposedDamageTarget::Player(PlayerId(1)),
                2,
                true,
            ),
            &mut ChaCha8Rng::seed_from_u64(1),
            &mut checked,
        )
        .unwrap();
        // Both candidates are visible in each of the two application rounds
        // and in the final round before the applied identities are filtered.
        assert_eq!(checked.candidates, 6);
        assert_eq!(checked.applied, 2);
        assert_eq!(checked.choices, 0);
    }

    #[test]
    fn audit_sees_both_duplicate_life_gain_replacements_before_folding() {
        let (mut game, _, object) = fixture();
        game.state[object]
            .replacement_effects
            .extend([(), ()].map(|()| ReplacementEffect::ModifyLifeGain {
                who: Actor::AnyPlayer,
                multiplier: 1,
                additional: 1,
            }));
        let mut checked = ReplacementChecks::default();
        audit_proposal(
            &game,
            "Life gain",
            life_change(PlayerId(0), 1),
            &mut ChaCha8Rng::seed_from_u64(1),
            &mut checked,
        )
        .unwrap();
        // Folding hides the second copy from the prompt, not from the audit.
        assert_eq!(checked.candidates, 6);
        assert_eq!(checked.applied, 2);
        assert_eq!(checked.choices, 0);
    }

    #[test]
    fn audit_sees_both_duplicate_mill_replacements_before_folding() {
        let (mut game, _, object) = fixture();
        game.state[object]
            .replacement_effects
            .extend([(), ()].map(|()| ReplacementEffect::ModifyMill {
                who: Actor::AnyPlayer,
                multiplier: 1,
                additional: 1,
            }));
        let mut checked = ReplacementChecks::default();
        audit_proposal(
            &game,
            "Mill",
            mill(PlayerId(0), 1),
            &mut ChaCha8Rng::seed_from_u64(1),
            &mut checked,
        )
        .unwrap();
        assert_eq!(checked.candidates, 6);
        assert_eq!(checked.applied, 2);
        assert_eq!(checked.choices, 0);
    }

    #[test]
    fn affected_player_is_the_stolen_permanents_or_stack_spells_controller_and_offboard_owner() {
        let (mut game, _, object) = fixture();
        let owner = PlayerId(0);
        let controller = PlayerId(1);
        game.state[object]
            .replacement_effects
            .extend(death_replacements());
        game.apply_continuous(
            None,
            controller,
            [Affected::Object(object)],
            Modification::Control,
            EffectDuration::EndOfTurn,
        );
        let mut batch = game.event_batch(
            EventBinding::None,
            [ProposedEvent::Sacrifice { target: object }],
        );
        assert_eq!(replacement_order(&mut game, &mut batch).0, controller);

        let card = card_in_hand(&mut game, owner, "Fearful Villager");
        game.state[card]
            .replacement_effects
            .extend(death_replacements());
        let to_graveyard = |g: &Game, target| {
            g.zone_move_proposal(target, ZoneType::Graveyard, ZoneEntry::default())
        };
        let mut batch = game.event_batch(EventBinding::None, [to_graveyard(&game, card)]);
        assert_eq!(replacement_order(&mut game, &mut batch).0, owner);

        let (spell, _) = game
            .announce_spell_on_stack(controller, card, CastChoices::default())
            .unwrap();
        let mut batch = game.event_batch(EventBinding::None, [to_graveyard(&game, spell)]);
        assert_eq!(replacement_order(&mut game, &mut batch).0, controller);
    }

    #[test]
    fn apnap_asks_active_player_even_when_their_replacement_proposal_is_second() {
        let (mut game, _, object) = fixture();
        let active = game.active_player();
        let other = game.non_active_player();
        game.state[object]
            .replacement_effects
            .extend([1, 2].map(|additional| ReplacementEffect::ModifyLifeGain {
                who: Actor::AnyPlayer,
                multiplier: 1,
                additional,
            }));
        let mut batch = game.event_batch(
            EventBinding::None,
            [life_change(other, 1), life_change(active, 1)],
        );
        for expected in [active, other] {
            let (player, candidates) = replacement_order(&mut game, &mut batch);
            assert_eq!(player, expected);
            assert_eq!(candidates.len(), 2);
            game.choose_replacement(&mut batch, &candidates[0]);
        }
        assert!(matches!(
            game.advance_event_batch(&mut batch, None),
            BatchProgress::Complete { .. }
        ));
        assert!(batch
            .events
            .iter()
            .all(|pending| pending.applied.len() == 2));
    }

    #[test]
    fn copy_choice_uses_entry_controller_before_night_and_other_entry_replacements() {
        let (mut game, model, _) = fixture();
        let controller = PlayerId(1);
        let villager = card_in_hand(&mut game, PlayerId(0), "Fearful Villager");
        game.state[villager].replacement_effects.extend([
            ReplacementEffect::enters_tapped(),
            ReplacementEffect::EntersAsCopy {
                tapped: false,
                on: EntryCopyScope::This(ObjectClause::creature()),
                exceptions: Vec::new(),
                additional_counters: None,
                copied_counters: false,
                then: Vec::new(),
            },
        ]);
        game.set_day_night(DayNight::Night);
        for (copy, expected_face) in [(Some(model), "Gray Ogre"), (None, "Fearsome Werewolf")] {
            let mut branch = game.clone();
            let event = branch.zone_move_proposal(
                villager,
                ZoneType::Battlefield,
                ZoneEntry {
                    controller: Some(controller),
                    ..Default::default()
                },
            );
            let mut batch = branch.event_batch(EventBinding::None, [event]);
            let BatchProgress::Decision(decision) = branch.advance_event_batch(&mut batch, None)
            else {
                panic!("the front-face copy replacement must be offered first");
            };
            let Decision::EnterAsCopy {
                player,
                replacement_index,
                candidates,
                ..
            } = *decision
            else {
                panic!("expected copy before other entry rules, got {decision:?}");
            };
            assert_eq!(player, controller);
            assert_eq!(
                candidates,
                [crate::state::game_object::Target::Permanent(model)]
            );
            branch.choose_entry_copy(
                &mut batch,
                replacement_index,
                copy.map(crate::state::game_object::Target::Permanent),
            );
            let result = branch.complete_immediate_batch(batch).remove(0);
            let entrant = branch
                .state
                .permanent_of(result.arrivals().next().unwrap())
                .unwrap();
            assert_eq!(branch.characteristics(entrant).name, expected_face);
            assert!(!branch.state.permanents[entrant].as_ref().unwrap().tapped);
        }
    }

    #[test]
    fn copying_a_new_definition_can_offer_its_own_replacement_at_the_same_index() {
        let (mut game, model, object) = fixture();
        let card = card_in_hand(&mut game, PlayerId(0), "Fearful Villager");
        for source in [object, card] {
            game.state[source]
                .replacement_effects
                .push(ReplacementEffect::EntersAsCopy {
                    tapped: false,
                    on: EntryCopyScope::This(ObjectClause::creature()),
                    exceptions: Vec::new(),
                    additional_counters: None,
                    copied_counters: false,
                    then: Vec::new(),
                });
        }
        let event = game.zone_move_proposal(card, ZoneType::Battlefield, ZoneEntry::default());
        let mut batch = game.event_batch(EventBinding::None, [event]);
        for choice in [
            Some(crate::state::game_object::Target::Permanent(model)),
            None,
        ] {
            let BatchProgress::Decision(decision) = game.advance_event_batch(&mut batch, None)
            else {
                panic!("the new definition has an unused copy replacement");
            };
            let Decision::EnterAsCopy {
                replacement_index, ..
            } = *decision
            else {
                panic!("expected copy choice, got {decision:?}");
            };
            assert_eq!(replacement_index, 0);
            game.choose_entry_copy(&mut batch, replacement_index, choice);
        }
        assert!(matches!(
            game.advance_event_batch(&mut batch, None),
            BatchProgress::Complete { .. }
        ));
        assert_eq!(batch.events[0].applied.len(), 2);
        unique_ids(batch.events[0].applied.iter().copied(), "applied").unwrap();
    }

    #[test]
    fn finishes_creation_then_entry_then_counter_replacements() {
        let (mut game, _, object) = fixture();
        let player = PlayerId(0);
        let goblin = CardPredicate {
            subtype: Some("Goblin".into()),
            ..Default::default()
        };
        game.state[object].replacement_effects.extend([
            ReplacementEffect::ReplaceTokenCreation {
                predicate: CardPredicate::default(),
                with: crate::state::card::TokenReplacement::Token("token.goblin_1_1_r".into()),
                optional: false,
            },
            modify_counters(),
        ]);
        game.state[object]
            .replacement_effects
            .extend([1, 2].map(|count| ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::other_you_control(goblin.clone()),
                kind: CounterKind::PlusOnePlusOne,
                count: count.into(),
                condition: None,
            }));
        let mut event = tokens(player, 1);
        let ProposedEvent::CreateTokens { entry, .. } = &mut event else {
            unreachable!()
        };
        entry.counters.change(CounterKind::PlusOnePlusOne, 1);
        let mut batch = game.event_batch(EventBinding::None, [event]);
        let (chooser, candidates) = replacement_order(&mut game, &mut batch);
        assert_eq!(chooser, player);
        assert_eq!(candidates.len(), 2);
        assert!(candidates.iter().all(|c| matches!(
            c.effect,
            crate::flow::proposed_event::CandidateEffect::Declared(
                ReplacementEffect::EntersWithCounters { .. }
            )
        )));
        game.choose_replacement(&mut batch, &candidates[0]);
        let result = game.complete_immediate_batch(batch).remove(0);
        let entrant = game
            .state
            .permanent_of(result.arrivals().next().unwrap())
            .unwrap();
        assert_eq!(game.characteristics(entrant).name, "Goblin Token");
        assert_eq!(
            game.state.permanents[entrant]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne),
            5
        );
    }
}
