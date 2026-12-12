//! Proofs for MTG-487: indistinguishable-object predicate, permanent/card/selection
//! offer folding, combat symmetry breaking and normalization, alias storage and
//! published-decision seam, and a debug-build soundness oracle.

use managym::state::ability::Actor;
use managym::state::ability::TriggerCondition;
use managym::state::ability::TurnStep;
use managym::state::permission::{PlayDuration, PlayTerms};

use std::collections::BTreeMap;

use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        decision_surface::{DecisionSubmission, DecisionVerb},
        env::{Env, RestoreOptions},
    },
    flow::{
        cast_permission::PlayGrant,
        trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent},
    },
    state::{
        ability::{DelayedExpiry, DelayedFrequency},
        binding::ObjectBinding,
        card::{Restriction, StaticAbility},
        effect::{Affected, ContinuousEffect, EffectDuration, MaxHandSize, Modification},
        game_object::{AbilitySource, ObjectId, PermanentId, PlayerId, Target},
        mana::Mana,
        permanent::{CounterKind, SpellEntry},
        player::{DecklistMode, GameSetup, ManaFloats, PlayerConfig},
        predicate::GraveyardArrival,
        zone::ZoneType,
    },
    Game,
};

fn deck(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
    entries
        .iter()
        .map(|&(name, n)| (name.to_string(), n))
        .collect()
}

fn position_with_skip(
    lands: &[&str],
    entries: &[(&str, usize)],
    spell: &str,
    skip_trivial: bool,
) -> Game {
    let list = deck(entries);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", list.clone()),
            PlayerConfig::new("p1", list),
        ],
        487,
        skip_trivial,
    );
    while game
        .action_space()
        .is_some_and(|s| s.kind != ActionSpaceKind::Priority)
    {
        game.step(0).unwrap();
    }
    let player = PlayerId(0);
    game.scenario_clear_hand(player);
    game.scenario_force_card_in_hand(player, spell).unwrap();
    for land in lands {
        game.scenario_force_battlefield(player, land, true).unwrap();
    }
    game.scenario_refresh_priority().unwrap();
    game
}

fn position(lands: &[&str], entries: &[(&str, usize)], spell: &str) -> Game {
    position_with_skip(lands, entries, spell, true)
}

fn try_step_matching(game: &mut Game, pred: impl Fn(&Action) -> bool) -> bool {
    if let Some(idx) = game.action_space().unwrap().actions.iter().position(pred) {
        game.step(idx).unwrap();
        true
    } else {
        false
    }
}

fn step_matching(game: &mut Game, pred: impl Fn(&Action) -> bool) {
    assert!(try_step_matching(game, pred), "expected matching action");
}

fn cast_first(game: &mut Game) {
    step_matching(game, |a| a.action_type() == ActionType::PriorityCastSpell);
}

fn pin_object(game: &mut Game, controller: PlayerId, object: ObjectId) {
    game.state.delayed_triggers.push(DelayedTrigger {
        remembered: vec![ObjectBinding {
            object,
            selection: None,
            known_to: [true, true],
        }],
        event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::End,
            Actor::AnyPlayer,
        ))),
        controller,
        source_identity: AbilitySource::exact(object),
        effects: DelayedEffects::new(Vec::new()),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::ThisTurn,
        x: 0,
        departed: None,
    });
}

fn create_ready_token(game: &mut Game, controller: PlayerId) -> PermanentId {
    let id = game.create_token("token.ally", controller).unwrap();
    game.state.permanents[id]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    id
}

fn grant_must_be_blocked(game: &mut Game, controller: PlayerId, perm: PermanentId) {
    let object = game.permanent_object(perm).unwrap();
    let timestamp = game.state.permanents[perm].as_ref().unwrap().timestamp;
    game.state.effects.push(ContinuousEffect {
        timestamp,
        source: None,
        controller,
        affected: Affected::Object(object),
        modification: Modification::Restriction(Restriction::MustBeBlocked),
        duration: EffectDuration::EndOfTurn,
        source_object: None,
    });
}

fn labels(game: &Game) -> Vec<String> {
    game.semantic_decision_frame()
        .unwrap()
        .offers
        .into_iter()
        .map(|o| o.label)
        .collect()
}

#[test]
fn manual_payment_kyoshi_village_plus_three_plains_folds_to_three_offers_with_aliases() {
    let entries = [
        ("Kyoshi Village", 4),
        ("Plains", 24),
        ("Youthful Knight", 12),
    ];
    let mut game = position(
        &["Kyoshi Village", "Plains", "Plains", "Plains"],
        &entries,
        "Youthful Knight",
    );
    cast_first(&mut game);

    assert_eq!(
        labels(&game),
        [
            "Tap Kyoshi Village for {G}/{W}",
            "Tap Plains for {W}",
            "PayCost",
        ]
    );
    let plains_objects: Vec<ObjectId> = game
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| game.state[p.object].name == "Plains")
        .map(|p| p.object)
        .collect();
    assert_eq!(plains_objects.len(), 3);
    assert_eq!(
        game.action_aliases(),
        &[(1, plains_objects[1]), (1, plains_objects[2])]
    );
    assert!(game.interchangeable(plains_objects[0], plains_objects[1]));
    assert!(game.interchangeable(plains_objects[0], plains_objects[2]));

    // Out-of-bounds step rolls back both action space and aliases.
    let saved_aliases = game.action_aliases().to_vec();
    assert!(game.step(99).is_err());
    assert_eq!(game.action_aliases(), saved_aliases.as_slice());
}

#[test]
fn manual_payment_eight_forests_and_one_mountain_folds_to_two_taps() {
    let entries = [("Forest", 24), ("Mountain", 8), ("Badgermole Cub", 8)];
    let mut game = position(
        &[
            "Forest", "Forest", "Forest", "Forest", "Forest", "Forest", "Forest", "Forest",
            "Mountain",
        ],
        &entries,
        "Badgermole Cub",
    );
    cast_first(&mut game);
    let actions = &game.action_space().unwrap().actions;
    let tap_names: Vec<String> = actions
        .iter()
        .filter_map(|a| match a {
            Action::TapForMana { permanent, .. } => {
                let obj = game.permanent_object(*permanent).unwrap();
                Some(game.state[obj].name.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(tap_names, ["Forest", "Mountain"]);
    assert_eq!(game.action_aliases().len(), 7);
    assert!(game.action_aliases().iter().all(|&(idx, _)| idx == 0));
}

#[test]
fn priority_all_floats_eight_forests_folds_to_one_tap_with_seven_aliases() {
    let entries = [("Forest", 32), ("Badgermole Cub", 8)];
    let mut game = position(&["Forest"; 8], &entries, "Badgermole Cub");
    game.mana_floats = [ManaFloats::All, ManaFloats::Off];
    game.scenario_refresh_priority().unwrap();

    let tap_indices: Vec<usize> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::TapForMana { .. }).then_some(i))
        .collect();
    assert_eq!(tap_indices.len(), 1);
    let tap_idx = tap_indices[0];
    assert_eq!(game.action_aliases().len(), 7);
    assert!(game.action_aliases().iter().all(|&(idx, _)| idx == tap_idx));
}

#[test]
fn convoke_with_four_identical_tokens_folds_to_one_waterbend_tap() {
    let entries = [("Plains", 24), ("Forest", 8), ("Guardian of Vitu-Ghazi", 8)];
    let mut game = position(
        &["Plains", "Plains", "Plains", "Forest"],
        &entries,
        "Guardian of Vitu-Ghazi",
    );
    let player = PlayerId(0);
    let mut tokens = Vec::new();
    for _ in 0..4 {
        let id = game.create_token("token.ally", player).unwrap();
        game.state.permanents[id]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        tokens.push(game.permanent_object(id).unwrap());
    }
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);

    let waterbend_taps: Vec<(usize, PermanentId)> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| match *a {
            Action::WaterbendTap { permanent, .. } => Some((i, permanent)),
            _ => None,
        })
        .collect();
    assert_eq!(waterbend_taps.len(), 1, "expected 1 folded convoke tap");
    let tap_idx = waterbend_taps[0].0;
    let tap_aliases: Vec<ObjectId> = game
        .action_aliases()
        .iter()
        .filter(|&&(idx, _)| idx == tap_idx)
        .map(|&(_, obj)| obj)
        .collect();
    assert_eq!(tap_aliases, tokens[1..]);
}

#[test]
fn distinguishing_permanent_state_blocks_interchangeability() {
    let entries = [("Plains", 24), ("Forest", 8), ("Gray Ogre", 8)];
    let game = position(&["Plains"; 3], &entries, "Gray Ogre");
    let player = PlayerId(0);
    let p0 = PermanentId(0);
    let p1 = PermanentId(1);
    let o0 = game.permanent_object(p0).unwrap();
    let o1 = game.permanent_object(p1).unwrap();
    assert!(game.interchangeable(o0, o1));

    // Equal ordinary counters (+1/+1) still fold; unequal counters stay separate.
    let mut counter_game = game.clone();
    counter_game.state.permanents[p0]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 1);
    assert!(!counter_game.interchangeable(o0, o1));
    counter_game.state.permanents[p1]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 1);
    assert!(counter_game.interchangeable(o0, o1));

    // Keyword counters carry timestamps (CR 613.7c) and never fold.
    let mut kw_game = game.clone();
    for p in [p0, p1] {
        let perm = kw_game.state.permanents[p].as_mut().unwrap();
        perm.change_counters(CounterKind::Trample, 1);
        let ts = perm.timestamp;
        perm.keyword_counter_timestamps
            .insert(CounterKind::Trample, ts);
    }
    assert!(!kw_game.interchangeable(o0, o1));

    // Layered (including granted) static abilities carry timestamps and never fold.
    let mut static_game = game.clone();
    for &o in &[o0, o1] {
        let ts = static_game.state.permanents[static_game.state.permanent_of(o).unwrap()]
            .as_ref()
            .unwrap()
            .timestamp;
        static_game.state.effects.push(ContinuousEffect {
            timestamp: ts,
            source: None,
            controller: player,
            affected: Affected::Object(o),
            modification: Modification::GrantStatic(Box::new(StaticAbility::controller_has(
                Modification::MaxHandSize(MaxHandSize::Unlimited),
            ))),
            duration: EffectDuration::EndOfTurn,
            source_object: None,
        });
    }
    assert!(!static_game.interchangeable(o0, o1));

    // Face-down manifests never fold (even when hiding identical cards).
    let manifest_entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let mut manifest_game = position(&["Mountain"; 4], &manifest_entries, "Gray Ogre");
    let mut manifested = Vec::new();
    for _ in 0..2 {
        manifest_game
            .scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
        let card = manifest_game
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .find(|&o| manifest_game.state[o].name == "Gray Ogre")
            .unwrap();
        manifested.push(manifest_game.manifest(card, player));
    }
    manifest_game.scenario_refresh_priority().unwrap();
    assert!(!manifest_game.interchangeable(manifested[0], manifested[1]));
    let turn_ups = manifest_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::TurnFaceUp { .. }))
        .count();
    assert_eq!(turn_ups, 2);

    // Settled spell_entry compares only (payment.is_some(), kicked, x).
    let mut entry_game = game.clone();
    let paid_a = std::sync::Arc::new(SpellEntry {
        kicked: false,
        x: 0,
        payment: Some(Default::default()),
        cast_from: None,
        cast_keyword: None,
    });
    let mut receipt_b = managym::state::payment::PaymentReceipt::default();
    receipt_b.pay_life(2);
    let paid_b = std::sync::Arc::new(SpellEntry {
        kicked: false,
        x: 0,
        payment: Some(receipt_b),
        cast_from: None,
        cast_keyword: None,
    });
    entry_game.state.permanents[p0]
        .as_mut()
        .unwrap()
        .spell_entry = Some(paid_a);
    entry_game.state.permanents[p1]
        .as_mut()
        .unwrap()
        .spell_entry = Some(paid_b);
    assert!(entry_game.interchangeable(o0, o1));

    // Kicked vs unkicked stays distinct.
    entry_game.state.permanents[p1]
        .as_mut()
        .unwrap()
        .spell_entry = Some(std::sync::Arc::new(SpellEntry {
        kicked: true,
        x: 0,
        payment: Some(Default::default()),
        cast_from: None,
        cast_keyword: None,
    }));
    assert!(!entry_game.interchangeable(o0, o1));
}

#[test]
fn self_gated_trigger_grants_fold_until_their_views_differ() {
    let entries = [
        ("Mountain", 24),
        ("Fire Nation Cadets", 8),
        ("It'll Quench Ya!", 8),
    ];
    let mut game = position(&["Mountain"; 2], &entries, "Fire Nation Cadets");
    let player = PlayerId(0);
    let [first, second] = [(); 2].map(|()| {
        game.scenario_force_battlefield(player, "Fire Nation Cadets", true)
            .unwrap()
    });
    game.scenario_refresh_priority().unwrap();
    let objects = [first, second].map(|id| game.permanent_object(id).unwrap());
    assert!(game.interchangeable(objects[0], objects[1]));

    // Meeting the gate grants each its own trigger, and they still fold.
    game.scenario_force_card_in_hand(player, "It'll Quench Ya!")
        .unwrap();
    let lesson = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .find(|&object| game.state[object].name == "It'll Quench Ya!")
        .unwrap();
    game.move_object(lesson, ZoneType::Graveyard);
    game.scenario_refresh_priority().unwrap();
    for id in [first, second] {
        assert_eq!(game.characteristics(id).triggered_abilities.len(), 1);
    }
    assert!(game.interchangeable(objects[0], objects[1]));

    let lose_abilities = |game: &mut Game, object, timestamp| {
        game.state.effects.push(ContinuousEffect {
            timestamp,
            source: None,
            controller: player,
            affected: Affected::Object(object),
            modification: Modification::LoseAllAbilities,
            duration: EffectDuration::EndOfTurn,
            source_object: None,
        });
    };
    let timestamp = |id: PermanentId| game.state.permanents[id].as_ref().unwrap().timestamp;
    let (older, newer) = (timestamp(first), timestamp(second));
    assert!(older < newer);

    let mut one_lost = game.clone();
    lose_abilities(&mut one_lost, objects[0], newer);
    assert!(one_lost.characteristics(first) != one_lost.characteristics(second));
    assert!(!one_lost.interchangeable(objects[0], objects[1]));

    // A loss older than the second copy still removes that copy's own grant
    // (CR 613.8), so the entry order of the two never shows.
    for object in objects {
        lose_abilities(&mut game, object, older);
    }
    assert!(game.characteristics(first) == game.characteristics(second));
    assert!(game.characteristics(second).static_abilities.is_empty());
}

#[test]
fn snapshot_and_game_over_preserve_and_clear_aliases() {
    let entries = [("Forest", 32), ("Badgermole Cub", 8)];
    let setup = GameSetup {
        players: vec![
            PlayerConfig::new("p0", deck(&entries)),
            PlayerConfig::new("p1", deck(&entries)),
        ],
        mana_floats: [ManaFloats::All, ManaFloats::Off],
        ..GameSetup::from(vec![])
    };
    let mut env = Env::new(487, true, false);
    env.reset(setup).unwrap();
    // Keep both opening hands.
    env.step(0).unwrap();
    env.step(0).unwrap();
    // Play a Forest from hand, pass until two Forests are on the battlefield, or inject.
    env.scenario_force_battlefield(0, "Forest", true).unwrap();
    env.scenario_force_battlefield(0, "Forest", true).unwrap();
    env.scenario_refresh().unwrap();

    let snapshot = env.snapshot().unwrap();
    let restored = snapshot.restore(RestoreOptions::default()).unwrap();
    // Both original and restored expose the same folded space and digest.
    assert_eq!(
        env.action_count().unwrap(),
        restored.action_count().unwrap()
    );
    assert_eq!(
        env.selected_witness().unwrap(),
        restored.selected_witness().unwrap()
    );

    // Game over clears aliases cleanly.
    let mut over = position(&["Forest"; 3], &entries, "Badgermole Cub");
    over.mana_floats = [ManaFloats::All, ManaFloats::Off];
    over.scenario_refresh_priority().unwrap();
    assert!(!over.action_aliases().is_empty());
    over.state.players[1].life = 0;
    let pass = over
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|a| matches!(a, Action::PassPriority { .. }))
        .unwrap();
    assert!(over.step(pass).unwrap());
    assert_eq!(over.action_space().unwrap().kind, ActionSpaceKind::GameOver);
    assert!(over.action_aliases().is_empty());
}

// ---------------------------------------------------------------------------
// Pass 2: Cards, selections, gates, distinguishing cases, and compound lowering.

#[test]
fn hand_play_land_and_cast_spell_fold_with_aliases() {
    let entries = [("Island", 16), ("Forest", 16), ("First-Time Flyer", 8)];
    let mut game = position(&["Island", "Island"], &entries, "First-Time Flyer");
    let player = PlayerId(0);
    game.scenario_force_card_in_hand(player, "First-Time Flyer")
        .unwrap();
    game.scenario_force_card_in_hand(player, "Forest").unwrap();
    game.scenario_force_card_in_hand(player, "Forest").unwrap();
    game.scenario_refresh_priority().unwrap();

    let actions = &game.action_space().unwrap().actions;
    let cast_indices: Vec<usize> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::CastSpell { .. }).then_some(i))
        .collect();
    let land_indices: Vec<usize> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::PlayLand { .. }).then_some(i))
        .collect();
    assert_eq!(
        cast_indices.len(),
        1,
        "two First-Time Flyers fold to one CastSpell"
    );
    assert_eq!(land_indices.len(), 1, "two Forests fold to one PlayLand");

    let hand_flyers: Vec<ObjectId> = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .filter(|&o| game.state[o].name == "First-Time Flyer")
        .collect();
    let hand_forests: Vec<ObjectId> = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .filter(|&o| game.state[o].name == "Forest")
        .collect();
    assert_eq!(hand_flyers.len(), 2);
    assert_eq!(hand_forests.len(), 2);
    assert!(game
        .action_aliases()
        .contains(&(cast_indices[0], hand_flyers[1])));
    assert!(game
        .action_aliases()
        .contains(&(land_indices[0], hand_forests[1])));
}

fn pass_until(game: &mut Game, pred: impl Fn(&Game) -> bool) {
    for _ in 0..16 {
        if pred(game) {
            return;
        }
        let pass = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .expect("expected PassPriority");
        game.step(pass).unwrap();
    }
    assert!(
        pred(game),
        "condition not reached; current space: {:?}",
        game.action_space().map(|s| s.kind)
    );
}

#[test]
fn discard_one_from_two_identical_cards_folds_and_skips_when_trivial() {
    // 38 Islands + 2 Chart a Course: after clearing hand and drawing 2, hand is 2 identical Islands.
    let entries = [("Island", 38), ("Chart a Course", 2)];
    let mut base = position(&["Island", "Island"], &entries, "Chart a Course");
    let player = PlayerId(0);
    // Ensure top 2 cards of library are Islands.
    let lib = base
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .to_vec();
    let islands: Vec<ObjectId> = lib
        .iter()
        .copied()
        .filter(|&o| base.state[o].name == "Island")
        .take(2)
        .collect();
    assert_eq!(islands.len(), 2);
    for obj in islands {
        base.state
            .zones
            .reposition(ZoneType::Library, player, obj, usize::MAX);
    }

    // With skip_trivial = false: Discard prompt folds the 2 identical Islands to 1 + 1 alias.
    let mut no_skip = base.clone();
    no_skip.skip_trivial = false;
    no_skip.scenario_refresh_priority().unwrap();
    cast_first(&mut no_skip);
    // Manual payment or auto-pay: if PayCost is offered, step it; then pass priority twice.
    if let Some(pay) = no_skip
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|a| matches!(a, Action::PayCost { .. }))
    {
        no_skip.step(pay).unwrap();
    }
    pass_until(&mut no_skip, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::Discard)
    });
    let hand: Vec<ObjectId> = no_skip
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .to_vec();
    assert_eq!(hand.len(), 2);
    assert_eq!(no_skip.action_space().unwrap().actions.len(), 1);
    assert_eq!(no_skip.action_aliases(), &[(0, hand[1])]);

    // With skip_trivial = true: Chart a Course resolves and skips the 2-identical-card Discard.
    let mut with_skip = base;
    with_skip.skip_trivial = true;
    with_skip.scenario_refresh_priority().unwrap();
    cast_first(&mut with_skip);
    pass_until(&mut with_skip, |g| g.state.stack_objects.is_empty());
    assert_eq!(with_skip.state.zones.size(ZoneType::Hand, player), 1);
    assert_eq!(with_skip.state.zones.size(ZoneType::Graveyard, player), 2);
    assert_eq!(
        with_skip.action_space().unwrap().kind,
        ActionSpaceKind::Priority
    );
}

#[test]
fn target_three_identical_opponent_tokens_share_one_candidate_address() {
    let entries = [("Mountain", 24), ("Lightning Bolt", 16)];
    let mut game = position(&["Mountain", "Mountain"], &entries, "Lightning Bolt");
    let opponent = PlayerId(1);
    let mut tokens = Vec::new();
    for _ in 0..3 {
        let id = game.create_token("token.ally", opponent).unwrap();
        tokens.push(game.permanent_object(id).unwrap());
    }
    game.scenario_refresh_priority().unwrap();

    let frame = game.semantic_decision_frame().unwrap();
    let addresses: Vec<_> = frame
        .object_candidates
        .iter()
        .map(|address| (address.offer_id, address.role, address.candidate_id))
        .collect();
    assert_eq!(addresses, [(0, 1, 2)]);

    // The announcement still folds the same permanent aliases.
    cast_first(&mut game);
    assert_eq!(
        game.action_space().unwrap().kind,
        ActionSpaceKind::ChooseTarget
    );
    let token_targets: Vec<usize> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| match *a {
            Action::ChooseTarget {
                target: Target::Permanent(perm),
                ..
            } if game
                .permanent_object(perm)
                .is_some_and(|o| tokens.contains(&o)) =>
            {
                Some(i)
            }
            _ => None,
        })
        .collect();
    assert_eq!(token_targets.len(), 1);
    let idx = token_targets[0];
    assert_eq!(game.action_aliases(), &[(idx, tokens[1]), (idx, tokens[2])]);
}

#[test]
fn foretell_folds_with_aliases() {
    // Two Sozin's Comet in hand -> one Foretell offer with one alias.
    let entries = [("Mountain", 24), ("Sozin's Comet", 16)];
    let mut game = position(&["Mountain", "Mountain"], &entries, "Sozin's Comet");
    let player = PlayerId(0);
    game.scenario_force_card_in_hand(player, "Sozin's Comet")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    let foretell_indices: Vec<usize> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::Foretell { .. }).then_some(i))
        .collect();
    assert_eq!(foretell_indices.len(), 1);
    let comets: Vec<ObjectId> = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .filter(|&o| game.state[o].name == "Sozin's Comet")
        .collect();
    assert_eq!(comets.len(), 2);
    assert!(game
        .action_aliases()
        .contains(&(foretell_indices[0], comets[1])));
}

#[test]
fn graveyard_activations_fold_only_when_readable_history_matches() {
    let player = PlayerId(0);
    let skeleton = "Reassembling Skeleton";
    for (extra_card, other_origin, offers) in [
        ("Mountain", ZoneType::Battlefield, 1),
        ("Night Nurse, Healer of Heroes", ZoneType::Battlefield, 2),
        ("Night Nurse, Healer of Heroes", ZoneType::Library, 1),
        ("Spider-Islanders", ZoneType::Library, 2),
        ("Norman Osborn", ZoneType::Library, 2),
    ] {
        let entries = [(extra_card, 1), ("Swamp", 23), (skeleton, 16)];
        let mut game = position(&["Swamp"; 2], &entries, skeleton);
        let from_hand = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let from_library = game
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .find(|&object| game.state[object].name == skeleton)
            .unwrap();
        let other = if other_origin == ZoneType::Battlefield {
            game.move_object(from_library, ZoneType::Battlefield)
        } else {
            from_library
        };
        let discarded = game.move_object(from_hand, ZoneType::Graveyard);
        let other = game.move_object(other, ZoneType::Graveyard);
        if other_origin == ZoneType::Library {
            assert!(game.interchangeable(discarded, other));
        }
        let (_, origin) = game
            .state
            .turn
            .graveyard_arrivals
            .make_mut()
            .iter_mut()
            .find(|(object, _)| *object == discarded)
            .unwrap();
        *origin = GraveyardArrival::Discarded;
        game.scenario_refresh_priority().unwrap();

        let activations: Vec<_> = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .enumerate()
            .filter_map(|(i, action)| {
                matches!(action, Action::ActivateCardAbility { .. }).then_some(i)
            })
            .collect();
        assert_eq!(activations.len(), offers, "{extra_card} / {other_origin:?}");
        if offers == 1 {
            assert!(game.action_aliases().contains(&(activations[0], other)));
        }
    }
}

/// CR 602.5b use limits are per object, but twins that spent the same one are
/// still the same choice.
#[test]
fn twins_fold_when_both_spent_their_once_each_turn_activation() {
    let gunner = "Thunderhead Gunner";
    let player = PlayerId(0);
    let mut game = position(&[], &[(gunner, 4), ("Mountain", 36)], "Mountain");
    for _ in 0..2 {
        game.scenario_force_card_in_hand(player, "Mountain")
            .unwrap();
    }
    let twins = [0, 1].map(|_| {
        game.scenario_force_battlefield(player, gunner, true)
            .unwrap()
    });
    game.scenario_refresh_priority().unwrap();
    let [first, second] = twins.map(|id| game.permanent_object(id).unwrap());
    assert!(game.interchangeable(first, second));

    for (twin, folds) in [(twins[0], false), (twins[1], true)] {
        step_matching(
            &mut game,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == twin),
        );
        while !game.state.stack_objects.is_empty()
            || game.action_space().unwrap().kind != ActionSpaceKind::Priority
        {
            if !try_step_matching(&mut game, |a| matches!(a, Action::PassPriority { .. })) {
                game.step(0).unwrap();
            }
        }
        assert_eq!(game.interchangeable(first, second), folds);
    }
}

#[test]
fn learn_folds_hand_discards_and_sideboard_lessons_via_entry_object() {
    let main = deck(&[("Island", 24), ("Pop Quiz", 16)]);
    let sb = deck(&[("Firebending Lesson", 4)]);
    let mut p0 = PlayerConfig::new("p0", main.clone());
    p0.deck.sideboard = sb;
    let p1 = PlayerConfig::new("p1", main);
    let mut game = Game::new(vec![p0, p1], 487, true);
    for _ in 0..2 {
        game.step(0).unwrap();
    }
    let player = PlayerId(0);
    game.scenario_clear_hand(player);
    game.scenario_force_card_in_hand(player, "Pop Quiz")
        .unwrap();
    game.scenario_force_card_in_hand(player, "Island").unwrap();
    game.scenario_force_card_in_hand(player, "Island").unwrap();
    for _ in 0..3 {
        game.scenario_force_battlefield(player, "Island", true)
            .unwrap();
    }
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);
    // Resolve Pop Quiz: pass priority twice, then land on Decision::Learn.
    for _ in 0..8 {
        if game
            .action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::Learn)
        {
            break;
        }
        let pass = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .unwrap();
        game.step(pass).unwrap();
    }
    assert_eq!(game.action_space().unwrap().kind, ActionSpaceKind::Learn);
    let actions = &game.action_space().unwrap().actions;
    let take_indices: Vec<usize> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::LearnTakeLesson { .. }).then_some(i))
        .collect();
    let discard_islands: Vec<usize> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| match *a {
            Action::LearnDiscard { object, .. } if game.state[object].name == "Island" => Some(i),
            _ => None,
        })
        .collect();
    assert_eq!(
        take_indices.len(),
        1,
        "4 identical sideboard Lessons fold to 1"
    );
    assert_eq!(
        discard_islands.len(),
        1,
        "identical hand Islands fold to 1 LearnDiscard"
    );
    let sb_aliases: Vec<_> = game
        .action_aliases()
        .iter()
        .filter(|&&(idx, _)| idx == take_indices[0])
        .collect();
    assert_eq!(sb_aliases.len(), 3);
}

#[test]
fn cost_component_sacrifice_and_delve_fold_with_aliases() {
    // Sacrifice additional cost (Deadly Precision) with 3 identical tokens -> 1 SelectCard.
    let sac_entries = [("Swamp", 24), ("Deadly Precision", 16)];
    let mut game = position(&["Swamp"], &sac_entries, "Deadly Precision");
    let player = PlayerId(0);
    let opponent = PlayerId(1);
    let opp_token = game.create_token("token.ally", opponent).unwrap();
    let mut my_tokens = Vec::new();
    for _ in 0..3 {
        let id = game.create_token("token.ally", player).unwrap();
        my_tokens.push(game.permanent_object(id).unwrap());
    }
    game.skip_trivial = false;
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);
    // Choose the opponent's token as target so none of my 3 tokens is referenced by the spell.
    let target_idx = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|a| {
            matches!(
                a,
                Action::ChooseTarget {
                    target: Target::Permanent(id),
                    ..
                } if *id == opp_token
            )
        })
        .unwrap();
    game.step(target_idx).unwrap();
    // Now at sacrifice cost component: 3 identical tokens fold to 1 SelectCard + 2 aliases.
    let sac_indices: Vec<usize> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::SelectCard { .. }).then_some(i))
        .collect();
    assert_eq!(sac_indices.len(), 1);
    assert_eq!(
        game.action_aliases(),
        &[
            (sac_indices[0], my_tokens[1]),
            (sac_indices[0], my_tokens[2])
        ]
    );

    // Delve (Teval, Arbiter of Virtue + 3 identical cards in graveyard) -> 1 Delve SelectCard.
    let delve_entries = [
        ("Swamp", 16),
        ("Forest", 16),
        ("Island", 8),
        ("Teval, Arbiter of Virtue", 4),
        ("Gray Ogre", 8),
    ];
    let mut delve_game = position(&["Swamp", "Forest"], &delve_entries, "Gray Ogre");
    delve_game
        .scenario_force_battlefield(player, "Teval, Arbiter of Virtue", true)
        .unwrap();
    let mut gy_cards = Vec::new();
    for _ in 0..3 {
        delve_game
            .scenario_force_card_in_hand(player, "Island")
            .unwrap();
        let card = *delve_game
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .last()
            .unwrap();
        gy_cards.push(delve_game.move_object(card, ZoneType::Graveyard));
    }
    delve_game.state.players[0]
        .mana_pool
        .add(&Mana::parse("R"), None);
    delve_game.scenario_refresh_priority().unwrap();
    cast_first(&mut delve_game);
    let delve_selects: Vec<usize> = delve_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::SelectCard { .. }).then_some(i))
        .collect();
    assert_eq!(
        delve_selects.len(),
        1,
        "3 identical graveyard Islands fold to 1 delve exile"
    );
    let delve_aliases: Vec<ObjectId> = delve_game
        .action_aliases()
        .iter()
        .filter(|&&(idx, _)| idx == delve_selects[0])
        .map(|&(_, obj)| obj)
        .collect();
    assert_eq!(delve_aliases, gy_cards[1..]);
}

#[test]
fn revealed_hand_folding_hides_opponent_drawn_this_turn() {
    use managym::{
        agent::observation::Observation, flow::turn::PlayerControl,
        state::ability::PlayerControlDuration,
    };

    let [viewer, owner] = [PlayerId(0), PlayerId(1)];
    let entries = [
        ("Plains", 20),
        ("Swamp", 12),
        ("Duress", 8),
        ("Fancy Footwork", 8),
        ("Sylvan Library", 8),
        ("Telepathy", 8),
    ];
    let mut base = position_with_skip(&["Swamp"], &entries, "Duress", false);
    pass_until(&mut base, |game| game.can_cast_sorceries(viewer));
    base.scenario_clear_hand(owner);
    base.scenario_force_battlefield(owner, "Sylvan Library", true)
        .unwrap();
    base.scenario_force_battlefield(viewer, "Telepathy", true)
        .unwrap();
    for _ in 0..2 {
        base.scenario_force_card_in_hand(owner, "Fancy Footwork")
            .unwrap();
    }
    let mut copies = base
        .state
        .zones
        .zone_objects(ZoneType::Hand, owner)
        .to_vec();
    copies.sort_unstable();
    let [survivor, alias] = [copies[0], copies[1]];
    let resolve_duress = |game: &mut Game| {
        game.scenario_refresh_priority().unwrap();
        cast_first(game);
        try_step_matching(game, |a| matches!(a, Action::ChooseTarget { .. }));
        try_step_matching(game, |a| matches!(a, Action::PayCost { .. }));
        pass_until(game, |g| {
            g.action_space().unwrap().kind == ActionSpaceKind::Discard
                || g.state.zones.zone_of(survivor) != Some(ZoneType::Hand)
        });
    };

    let mut no_history = base.clone();
    resolve_duress(&mut no_history);
    assert_eq!(no_history.action_aliases(), &[(0, alias)]);
    for drawn in [survivor, alias] {
        let mut game = base.clone();
        game.state.turn.drawn_this_turn.push(drawn);
        assert!(!game.interchangeable(survivor, alias));
        resolve_duress(&mut game);
        let space = game.action_space().unwrap();
        assert_eq!(space, no_history.action_space().unwrap());
        assert_eq!(
            space.actions,
            [Action::SelectCard {
                player: viewer,
                object: survivor
            }]
        );
        assert_eq!(game.action_aliases(), &[(0, alias)]);
        assert_eq!(
            game.decision_offer_aliases(viewer),
            no_history.decision_offer_aliases(viewer)
        );
        assert_eq!(game.decision_offer_aliases(viewer)[0].len(), 1);
        assert_eq!(
            Observation::for_player(&game, viewer),
            Observation::for_player(&no_history, viewer)
        );

        let mut cleared = no_history.clone();
        game.step(0).unwrap();
        cleared.step(0).unwrap();
        assert_eq!(
            game.state
                .zones
                .zone_objects(ZoneType::Hand, owner)
                .to_vec(),
            &[alias]
        );
        assert_eq!(
            Observation::for_player(&game, viewer),
            Observation::for_player(&cleared, viewer)
        );
    }

    for (player, controller) in [(owner, viewer), (viewer, owner)] {
        let mut controlled = base.clone();
        controlled.state.turn.drawn_this_turn.push(alias);
        controlled.state.turn.player_controls.push(PlayerControl {
            player,
            controller,
            duration: PlayerControlDuration::NextTurn,
            active: true,
        });
        resolve_duress(&mut controlled);
        let space = controlled.action_space().unwrap();
        assert_eq!(space.player, Some(controller));
        assert_eq!(space.actions.len(), 2);
        assert!(controlled.action_aliases().is_empty());
    }

    base.state.turn.drawn_this_turn.push(alias);
    base.skip_trivial = true;
    base.scenario_force_card_in_hand(viewer, "Plains").unwrap();
    let mut distinct = base.clone();
    resolve_duress(&mut base);
    assert_ne!(base.action_space().unwrap().kind, ActionSpaceKind::Discard);
    assert_eq!(
        base.state
            .zones
            .zone_objects(ZoneType::Hand, owner)
            .to_vec(),
        &[alias]
    );
    distinct
        .scenario_force_card_in_hand(owner, "Duress")
        .unwrap();
    resolve_duress(&mut distinct);
    assert_eq!(
        distinct.action_space().unwrap().kind,
        ActionSpaceKind::Discard
    );
    assert_eq!(distinct.action_space().unwrap().actions.len(), 2);
    assert_eq!(distinct.action_aliases().len(), 1);
}

#[test]
fn revealed_hand_folded_offer_replays_after_cold_restore() {
    use managym::{
        agent::env::GameSnapshot,
        decision::Command,
        flow::{
            state_edit::{CardDestination, GameStateEdit},
            turn::StepKind,
        },
    };

    let mut env = Env::new(487, false, false);
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new(
            "chooser",
            deck(&[
                ("Island", 20),
                ("Swamp", 16),
                ("Duress", 2),
                ("Ancestral Recall", 2),
            ]),
        ),
        PlayerConfig::new(
            "owner",
            deck(&[("Fancy Footwork", 39), ("Sylvan Library", 1)]),
        ),
    ]);
    setup.mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    env.reset(setup).unwrap();
    env.step(0).unwrap();
    env.step(0).unwrap();

    let battlefield = |player, name: &str| GameStateEdit::MoveToBattlefield {
        player,
        name: name.into(),
        zone: None,
        controller: None,
        ready: true,
        tapped: false,
        attached_to: None,
    };
    let hand = |player, name: &str| GameStateEdit::MoveCard {
        player,
        name: name.into(),
        zone: None,
        to: CardDestination::Hand,
    };
    env.edit_game_state(
        (0..2)
            .map(|player| GameStateEdit::ClearHand { player })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    env.edit_game_state([
        battlefield(0, "Island"),
        battlefield(0, "Swamp"),
        battlefield(1, "Sylvan Library"),
        hand(0, "Ancestral Recall"),
        hand(1, "Fancy Footwork"),
    ])
    .unwrap();

    let step = |env: &mut Env, kind: ActionType| {
        let obs = env.decision_observation().unwrap();
        let index = obs
            .action_space
            .actions
            .iter()
            .position(|offer| {
                offer.action_type == kind
                    && (kind != ActionType::ChooseTarget || offer.focus == [obs.opponent.id])
            })
            .unwrap_or_else(|| panic!("expected {kind:?} in {:?}", obs.action_space));
        env.step(index as i64).unwrap();
    };
    while env.decision_observation().unwrap().turn.step != StepKind::Main {
        step(&mut env, ActionType::PriorityPassPriority);
    }
    step(&mut env, ActionType::PriorityCastSpell);
    step(&mut env, ActionType::ChooseTarget);
    for _ in 0..2 {
        step(&mut env, ActionType::PriorityPassPriority);
    }

    env.edit_game_state([hand(0, "Duress")]).unwrap();
    step(&mut env, ActionType::PriorityCastSpell);
    if env.decision_observation().unwrap().action_space.actions[0].action_type
        == ActionType::ChooseTarget
    {
        step(&mut env, ActionType::ChooseTarget);
    }
    for _ in 0..2 {
        step(&mut env, ActionType::PriorityPassPriority);
    }
    let frame = env.semantic_decision_frame().unwrap();
    assert_eq!(frame.offers.len(), 1);
    let observation = env.decision_observation().unwrap();
    assert_eq!(
        observation.action_space.action_space_type,
        ActionSpaceKind::Discard
    );
    assert_eq!(
        observation
            .opponent_cards
            .iter()
            .filter(|card| card.zone == ZoneType::Hand)
            .count(),
        4
    );
    let command = Command {
        command_id: "discard-revealed-copy".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[0].id.0,
        object_preconditions: Vec::new(),
    };
    let recorded = serde_json::to_string(&command).unwrap();
    let snapshot = env.snapshot().unwrap();
    let mut restored = GameSnapshot::from_replay_json(&snapshot.to_replay_json().unwrap())
        .unwrap()
        .restore(RestoreOptions::default())
        .unwrap();
    env.execute_semantic_command(&command).unwrap();
    restored
        .execute_semantic_command(&serde_json::from_str(&recorded).unwrap())
        .unwrap();
    assert_eq!(
        restored.state_digest().unwrap(),
        env.state_digest().unwrap()
    );
}

#[test]
fn distinguishing_card_and_selection_cases_stay_separate() {
    let entries = [
        ("Island", 16),
        ("Plains", 16),
        ("Swamp", 8),
        ("First-Time Flyer", 8),
        ("Fancy Footwork", 8),
        ("Duress", 8),
        ("Yue, the Moon Spirit", 4),
    ];

    // 1. Pinned reveal (ObjectBinding.known_to) keeps identical hand cards separate.
    let mut pin_game = position(&["Island", "Island"], &entries, "First-Time Flyer");
    let player = PlayerId(0);
    pin_game
        .scenario_force_card_in_hand(player, "First-Time Flyer")
        .unwrap();
    let flyers: Vec<ObjectId> = pin_game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .to_vec();
    assert!(pin_game.interchangeable(flyers[0], flyers[1]));
    pin_object(&mut pin_game, player, flyers[0]);
    pin_game.scenario_refresh_priority().unwrap();
    assert!(!pin_game.interchangeable(flyers[0], flyers[1]));
    let cast_count = pin_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::CastSpell { .. }))
        .count();
    assert_eq!(cast_count, 2, "pinned hand copy must stay separate");

    // 2. Cast permission (PlayGrant on one copy) keeps copies separate.
    let mut grant_game = position(&["Island", "Island"], &entries, "First-Time Flyer");
    grant_game
        .scenario_force_card_in_hand(player, "First-Time Flyer")
        .unwrap();
    let g_flyers: Vec<ObjectId> = grant_game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .to_vec();
    grant_game.state.cast_permissions.grants.push(PlayGrant {
        key: 1,
        ..PlayGrant::new(
            g_flyers[0],
            player,
            PlayDuration::ThisTurn,
            PlayTerms {
                flash: true,
                ..PlayTerms::default()
            },
        )
    });
    assert!(!grant_game.interchangeable(g_flyers[0], g_flyers[1]));

    // 3. Multi-target spell (Fancy Footwork, up to 2 targets): chosen-so-far is named,
    // remaining unchosen identical tokens still fold.
    let mut multi_game = position(&["Plains", "Plains", "Plains"], &entries, "Fancy Footwork");
    multi_game.skip_trivial = false;
    let mut tokens = Vec::new();
    for _ in 0..3 {
        let id = multi_game.create_token("token.ally", player).unwrap();
        tokens.push(multi_game.permanent_object(id).unwrap());
    }
    multi_game.scenario_refresh_priority().unwrap();
    cast_first(&mut multi_game);
    // First target prompt: 3 identical tokens fold to 1 with 2 aliases.
    let first_targets: Vec<usize> = multi_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::ChooseTarget { .. }).then_some(i))
        .collect();
    assert_eq!(first_targets.len(), 1);
    assert_eq!(multi_game.action_aliases().len(), 2);
    // Pick the first token.
    multi_game.step(first_targets[0]).unwrap();
    // Second target prompt: token[0] is in `chosen`, so tokens[1] and tokens[2] fold to 1 target + Decline.
    assert!(!multi_game.interchangeable(tokens[0], tokens[1]));
    assert!(multi_game.interchangeable(tokens[1], tokens[2]));
    let second_targets: Vec<usize> = multi_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::ChooseTarget { .. }).then_some(i))
        .collect();
    assert_eq!(second_targets.len(), 1);
    assert_eq!(
        multi_game.action_aliases(),
        &[(second_targets[0], tokens[2])]
    );

    // 4. DiscardFromRevealedHand (deleted definition-only dedup): folds unreferenced copies
    // with alias, keeps pinned copy separate.
    let mut rev_base = position(&["Swamp"], &entries, "Duress");
    let opp = PlayerId(1);
    rev_base.scenario_clear_hand(opp);
    rev_base
        .scenario_force_card_in_hand(opp, "Fancy Footwork")
        .unwrap();
    rev_base
        .scenario_force_card_in_hand(opp, "Fancy Footwork")
        .unwrap();
    let mut opp_hand: Vec<ObjectId> = rev_base
        .state
        .zones
        .zone_objects(ZoneType::Hand, opp)
        .to_vec();
    opp_hand.sort_unstable();

    // Unpinned: resolves Duress -> DiscardFromRevealedHand folds to 1 SelectCard + 1 alias.
    let mut rev_unpinned = rev_base.clone();
    rev_unpinned.skip_trivial = false;
    rev_unpinned.scenario_refresh_priority().unwrap();
    cast_first(&mut rev_unpinned);
    try_step_matching(&mut rev_unpinned, |a| {
        matches!(a, Action::ChooseTarget { .. })
    });
    try_step_matching(&mut rev_unpinned, |a| matches!(a, Action::PayCost { .. }));
    pass_until(&mut rev_unpinned, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::Discard)
    });
    assert_eq!(rev_unpinned.action_space().unwrap().actions.len(), 1);
    assert_eq!(rev_unpinned.action_aliases(), &[(0, opp_hand[1])]);

    // Pinned copy: pinning opp_hand[0] keeps both copies separate (previously broken by dedup).
    let mut rev_pinned = rev_base;
    rev_pinned.skip_trivial = false;
    pin_object(&mut rev_pinned, player, opp_hand[0]);
    rev_pinned.scenario_refresh_priority().unwrap();
    cast_first(&mut rev_pinned);
    try_step_matching(&mut rev_pinned, |a| {
        matches!(a, Action::ChooseTarget { .. })
    });
    try_step_matching(&mut rev_pinned, |a| matches!(a, Action::PayCost { .. }));
    pass_until(&mut rev_pinned, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::Discard)
    });
    assert_eq!(rev_pinned.action_space().unwrap().actions.len(), 2);
    assert!(rev_pinned.action_aliases().is_empty());

    // 5. CastDuringResolution from hand (Yue, the Moon Spirit; deleted definition-only dedup):
    // folds unreferenced noncreature hand copies with alias, keeps pinned copy separate.
    let mut free_base = position(&["Island"; 5], &entries, "Fancy Footwork");
    free_base
        .scenario_force_card_in_hand(player, "Fancy Footwork")
        .unwrap();
    let yue = free_base
        .scenario_force_battlefield(player, "Yue, the Moon Spirit", true)
        .unwrap();
    free_base.state.permanents[yue]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    let mut free_hand: Vec<ObjectId> = free_base
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .to_vec();
    free_hand.sort_unstable();

    let mut free_unpinned = free_base.clone();
    free_unpinned.scenario_refresh_priority().unwrap();
    step_matching(
        &mut free_unpinned,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == yue),
    );
    try_step_matching(&mut free_unpinned, |a| matches!(a, Action::PayCost { .. }));
    pass_until(&mut free_unpinned, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::LookAndSelect)
    });
    assert_eq!(
        free_unpinned.action_space().unwrap().actions.len(),
        2,
        "1 folded free-cast + Decline"
    );
    assert_eq!(free_unpinned.action_aliases(), &[(0, free_hand[1])]);

    let mut free_pinned = free_base;
    pin_object(&mut free_pinned, player, free_hand[0]);
    free_pinned.scenario_refresh_priority().unwrap();
    step_matching(
        &mut free_pinned,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == yue),
    );
    try_step_matching(&mut free_pinned, |a| matches!(a, Action::PayCost { .. }));
    pass_until(&mut free_pinned, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::LookAndSelect)
    });
    assert_eq!(
        free_pinned.action_space().unwrap().actions.len(),
        3,
        "pinned copy stays separate + Decline"
    );
    assert!(free_pinned.action_aliases().is_empty());
}

#[test]
fn select_card_decision_and_zone_gates_block_disallowed_folding() {
    // Decision gate: Crashing Wave (X = 0) -> DistributeCounters never folds identical
    // tapped opponent creatures.
    let wave_entries = [("Island", 24), ("Crashing Wave", 16)];
    let mut wave_game = position(&["Island", "Island"], &wave_entries, "Crashing Wave");
    let opp = PlayerId(1);
    for _ in 0..2 {
        let id = wave_game.create_token("token.ally", opp).unwrap();
        wave_game.state.permanents[id].as_mut().unwrap().tapped = true;
    }
    wave_game.scenario_refresh_priority().unwrap();
    cast_first(&mut wave_game);
    // Announce X = 0 if not already auto-chosen by skip_trivial.
    if let Some(x0) = wave_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|a| matches!(a, Action::ChooseMode { mode: 0, .. }))
    {
        wave_game.step(x0).unwrap();
    }
    pass_until(&mut wave_game, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::LookAndSelect)
    });
    assert_eq!(
        wave_game.action_space().unwrap().actions.len(),
        2,
        "DistributeCounters must not fold identical tapped opponent creatures"
    );
    assert!(wave_game.action_aliases().is_empty());

    // Zone & decision gates: Accumulate Wisdom over 3 identical top-of-library Islands
    // keeps LookAndSelect (Library zone gate) and OrderLibrary (decision + zone gate) unfolded.
    let wisdom_entries = [("Island", 38), ("Accumulate Wisdom", 2)];
    let mut lib_game = position(&["Island", "Island"], &wisdom_entries, "Accumulate Wisdom");
    let player = PlayerId(0);
    let lib = lib_game
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .to_vec();
    let top_islands: Vec<ObjectId> = lib
        .iter()
        .copied()
        .filter(|&o| lib_game.state[o].name == "Island")
        .take(3)
        .collect();
    assert_eq!(top_islands.len(), 3);
    for obj in top_islands {
        lib_game
            .state
            .zones
            .reposition(ZoneType::Library, player, obj, usize::MAX);
    }
    lib_game.scenario_refresh_priority().unwrap();
    cast_first(&mut lib_game);
    pass_until(&mut lib_game, |g| {
        g.action_space()
            .is_some_and(|s| s.kind == ActionSpaceKind::LookAndSelect)
    });
    let select_count = lib_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::SelectCard { .. }))
        .count();
    assert_eq!(
        select_count, 3,
        "Library SelectCard must not fold identical library cards"
    );
    assert!(lib_game.action_aliases().is_empty());

    // Pick one of the 3 Islands for hand -> OrderLibrary over the remaining 2 identical Islands.
    lib_game.step(0).unwrap();
    let order_count = lib_game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::SelectCard { .. }))
        .count();
    assert_eq!(
        order_count, 2,
        "OrderLibrary must not fold identical library cards"
    );
    assert!(lib_game.action_aliases().is_empty());
}

// Debug-build behavioral soundness oracle over seeded Academy-matchup games.

fn curated_players() -> Vec<PlayerConfig> {
    let lessons = deck(&[
        ("Island", 9),
        ("Mountain", 8),
        ("Tiger-Seal", 2),
        ("Otter-Penguin", 2),
        ("Fire Nation Cadets", 2),
        ("First-Time Flyer", 2),
        ("Forecasting Fortune Teller", 1),
        ("Dragonfly Swarm", 1),
        ("Firebending Lesson", 4),
        ("Igneous Inspiration", 2),
        ("Pop Quiz", 2),
        ("Divide by Zero", 2),
        ("It'll Quench Ya!", 2),
        ("Accumulate Wisdom", 2),
    ]);
    let allies = deck(&[
        ("Plains", 9),
        ("Forest", 8),
        ("Water Tribe Rallier", 2),
        ("Invasion Reinforcements", 2),
        ("Compassionate Healer", 2),
        ("Earth Kingdom Jailer", 2),
        ("White Lotus Reinforcements", 2),
        ("Earth King's Lieutenant", 2),
        ("Kyoshi Warriors", 2),
        ("Badgermole Cub", 2),
        ("Suki, Kyoshi Warrior", 1),
        ("South Pole Voyager", 1),
        ("Allies at Last", 2),
        ("Yip Yip!", 1),
        ("Fancy Footwork", 2),
    ]);
    let mut lessons_player = PlayerConfig::new("lessons", lessons);
    lessons_player.deck.sideboard = deck(&[("Firebending Lesson", 2), ("Igneous Inspiration", 2)]);
    vec![lessons_player, PlayerConfig::new("allies", allies)]
}

fn substitute_alias(game: &Game, action: &Action, alias_object: ObjectId) -> Action {
    let perm = game.state.permanent_of(alias_object);
    match action.clone() {
        Action::TapForMana { player, .. } => Action::TapForMana {
            player,
            permanent: perm.expect("permanent alias for TapForMana"),
        },
        Action::ActivateAbility {
            player,
            ability_index,
            ..
        } => Action::ActivateAbility {
            player,
            permanent: perm.expect("permanent alias for ActivateAbility"),
            ability_index,
        },
        Action::WaterbendTap { player, .. } => Action::WaterbendTap {
            player,
            permanent: perm.expect("permanent alias for WaterbendTap"),
        },
        Action::PlayLand {
            profile,
            player,
            route,
            ..
        } => Action::PlayLand {
            profile,
            player,
            object: alias_object,
            route,
        },
        Action::CastSpell {
            profile,
            player,
            route,
            ..
        } => Action::CastSpell {
            profile,
            player,
            object: alias_object,
            route,
        },
        Action::ActivateCardAbility {
            player,
            ability_index,
            ..
        } => Action::ActivateCardAbility {
            player,
            object: alias_object,
            ability_index,
        },
        Action::Foretell { player, .. } => Action::Foretell {
            player,
            object: alias_object,
        },
        Action::ChooseTarget {
            player,
            target: Target::Permanent(_),
        } => Action::ChooseTarget {
            player,
            target: Target::Permanent(perm.expect("permanent alias for ChooseTarget")),
        },
        Action::ChooseTarget {
            player,
            target: Target::GraveyardCard(_),
        } => Action::ChooseTarget {
            player,
            target: Target::GraveyardCard(alias_object),
        },
        Action::SelectCard { player, .. } => Action::SelectCard {
            player,
            object: alias_object,
        },
        Action::LearnDiscard { player, .. } => Action::LearnDiscard {
            player,
            object: alias_object,
        },
        Action::LearnTakeLesson { player, .. } => Action::LearnTakeLesson {
            player,
            object: alias_object,
        },
        Action::DeclareBlocker {
            player,
            blocker,
            attacker: Some(_),
        } => Action::DeclareBlocker {
            player,
            blocker,
            attacker: Some(perm.expect("permanent alias for DeclareBlocker")),
        },
        other => panic!("unexpected folded action variant: {other:?}"),
    }
}

/// Id-free observable description of one object, used both to tie-break the
/// oracle's deterministic continuation policy and to compare post-step traces.
fn object_signature(game: &Game, object: ObjectId) -> String {
    let Some(zone) = game.state.zones.zone_of(object) else {
        let obj = &game.state.objects[object.slot()];
        return format!("outside:{}:o{}", obj.name, obj.owner.0);
    };
    let obj = &game.state[object];
    if let Some(perm_id) = game.state.permanent_of(object) {
        let p = game.state.permanents[perm_id].as_ref().unwrap();
        let view = game.characteristics(perm_id);
        let counters: Vec<String> = p
            .counters
            .iter()
            .map(|(k, n)| format!("{}:{n}", k.name()))
            .collect();
        format!(
            "bf:{}:o{}:c{}:tap{}:dmg{}:atk{}:pt{}/{}:fd{}:cnt[{}]",
            view.name,
            obj.owner.0,
            p.controller.0,
            u8::from(p.tapped),
            p.damage,
            u8::from(p.attacking),
            view.power,
            view.toughness,
            u8::from(obj.is_face_down()),
            counters.join(",")
        )
    } else {
        format!("{zone:?}:{}:o{}", obj.name, obj.owner.0)
    }
}

/// Id-free action key combining the human label and the id-free state of any
/// object the action names, so ties between e.g. tapped and untapped copies
/// resolve identically across clones regardless of storage slot ordering.
fn action_key(game: &Game, label: &str, action: &Action) -> String {
    let subject = match *action {
        Action::PlayLand { object, .. }
        | Action::CastSpell { object, .. }
        | Action::ActivateCardAbility { object, .. }
        | Action::Foretell { object, .. }
        | Action::Suspend { object, .. }
        | Action::TurnFaceUp { object, .. }
        | Action::ScryCard { object, .. }
        | Action::LearnTakeLesson { object, .. }
        | Action::LearnDiscard { object, .. }
        | Action::SelectCard { object, .. } => object_signature(game, object),
        Action::ActivateAbility { permanent, .. }
        | Action::DeclareAttacker { permanent, .. }
        | Action::WaterbendTap { permanent, .. }
        | Action::TapForMana { permanent, .. } => game
            .permanent_object(permanent)
            .map(|o| object_signature(game, o))
            .unwrap_or_default(),
        Action::DeclareBlocker {
            blocker, attacker, ..
        } => {
            let b = game
                .permanent_object(blocker)
                .map(|o| object_signature(game, o))
                .unwrap_or_default();
            let a = attacker
                .and_then(|id| game.permanent_object(id))
                .map(|o| object_signature(game, o))
                .unwrap_or_else(|| "none".into());
            format!("{b}->{a}")
        }
        Action::ChooseTarget { target, .. } => match target {
            Target::Player(p) => format!("player:{}", p.0),
            Target::Permanent(id) => game
                .permanent_object(id)
                .map(|o| object_signature(game, o))
                .unwrap_or_default(),
            Target::StackSpell(o) | Target::GraveyardCard(o) | Target::ExiledCard(o) => {
                object_signature(game, o)
            }
            Target::StackAbility(_) => "stack_ability".into(),
        },
        Action::ChooseTrigger { .. }
        | Action::PassPriority { .. }
        | Action::Decline { .. }
        | Action::PayCost { .. }
        | Action::ChooseMode { .. } => String::new(),
    };
    format!("{label}|{subject}")
}

#[derive(Debug, PartialEq, Eq)]
struct TraceStep {
    winner: Option<usize>,
    turn: u32,
    life: [i32; 2],
    mana: [[u8; 6]; 2],
    zones: Vec<Vec<String>>,
    offered_keys: Vec<String>,
}

fn snapshot_trace(game: &Game) -> TraceStep {
    let mut zones = Vec::new();
    for seat in [PlayerId(0), PlayerId(1)] {
        for zone in [
            ZoneType::Battlefield,
            ZoneType::Hand,
            ZoneType::Graveyard,
            ZoneType::Exile,
        ] {
            let mut entries: Vec<String> = game
                .state
                .zones
                .zone_objects(zone, seat)
                .iter()
                .map(|&o| object_signature(game, o))
                .collect();
            entries.sort();
            zones.push(entries);
        }
        let lib: Vec<String> = game
            .state
            .zones
            .zone_objects(ZoneType::Library, seat)
            .iter()
            .map(|&o| game.state[o].name.clone())
            .collect();
        zones.push(lib);
    }
    let stack: Vec<String> = game
        .state
        .stack_objects
        .iter()
        .map(|s| {
            format!(
                "{:?}:{}",
                s.controller(),
                s.source_definition_id().map_or(0, |id| id.0)
            )
        })
        .collect();
    zones.push(stack);

    let mut offered_keys = Vec::new();
    if !game.is_game_over() {
        let space = game.action_space().expect("live action space");
        let frame = game.semantic_decision_frame().expect("decision frame");
        offered_keys = space
            .actions
            .iter()
            .zip(&frame.offers)
            .map(|(a, o)| action_key(game, &o.label, a))
            .collect();
        offered_keys.sort();
    }

    TraceStep {
        winner: game.winner_index(),
        turn: game.state.turn.turn_number,
        life: [game.state.players[0].life, game.state.players[1].life],
        mana: [
            game.state.players[0].mana_pool.mana().mana,
            game.state.players[1].mana_pool.mana().mana,
        ],
        zones,
        offered_keys,
    }
}

fn pick_deterministic_index(game: &Game, step_num: usize) -> usize {
    let space = game.action_space().unwrap();
    let frame = game.semantic_decision_frame().unwrap();
    let mut indexed: Vec<(String, usize)> = space
        .actions
        .iter()
        .zip(&frame.offers)
        .enumerate()
        .map(|(i, (a, o))| (action_key(game, &o.label, a), i))
        .collect();
    indexed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    indexed[step_num % indexed.len()].1
}

fn verify_folded_pair(base: &Game, surviving_idx: usize, alias_object: ObjectId, horizon: usize) {
    let kept_action = base.action_space().unwrap().actions[surviving_idx].clone();
    let removed_action = substitute_alias(base, &kept_action, alias_object);

    let mut kept_branch = base.clone();
    let mut removed_branch = base.clone();
    removed_branch.action_space_mut().unwrap().actions[surviving_idx] = removed_action.clone();

    kept_branch.step(surviving_idx).unwrap();
    removed_branch.step(surviving_idx).unwrap();

    let mut history = Vec::new();
    for step_num in 0..horizon {
        let left = snapshot_trace(&kept_branch);
        let right = snapshot_trace(&removed_branch);
        assert_eq!(
            left, right,
            "oracle divergence at continuation step {step_num} after folding {kept_action:?} vs {removed_action:?} (alias {alias_object:?}); history={history:?}"
        );
        if kept_branch.is_game_over() {
            break;
        }
        let left_idx = pick_deterministic_index(&kept_branch, step_num);
        let right_idx = pick_deterministic_index(&removed_branch, step_num);
        let la = kept_branch.action_space().unwrap().actions[left_idx].clone();
        let ra = removed_branch.action_space().unwrap().actions[right_idx].clone();
        // A London mulligan redraw shuffles the unordered hand into the library
        // with Fisher-Yates (uniformly distributed, but dependent on the
        // pre-shuffle hand slot index under a fixed PRNG seed).
        if kept_branch.state.turn.turn_number == 0
            && matches!(la, Action::ChooseMode { mode: 1, .. })
        {
            break;
        }
        history.push((step_num, la, ra));
        kept_branch.step(left_idx).unwrap();
        removed_branch.step(right_idx).unwrap();
    }
}

#[test]
fn soundness_oracle_on_curated_matchups() {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let mut checked_folds = 0usize;
    let mut decisions = 0usize;
    let mut folded_decisions = 0usize;
    let mut actions_before = 0usize;
    let mut actions_after = 0usize;
    for (floats, seeds, max_per_game) in [
        ([ManaFloats::Off; 2], 0u64..8, 12usize),
        ([ManaFloats::Usable; 2], 12u64..15, 8usize),
        ([ManaFloats::All; 2], 18u64..20, 8usize),
    ] {
        for seed in seeds {
            let mut setup = GameSetup::from(curated_players());
            setup.mana_floats = floats;
            let mut game = Game::new(setup, seed, true);
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_mul(1_000_003) ^ 487);
            let mut game_checks = 0usize;

            for _ in 0..140 {
                if game.is_game_over() {
                    break;
                }
                let aliases = game.action_aliases().to_vec();
                let after = game.action_space().unwrap().actions.len();
                if floats == [ManaFloats::Off; 2] {
                    decisions += 1;
                    actions_after += after;
                    actions_before += after + aliases.len();
                    if !aliases.is_empty() {
                        folded_decisions += 1;
                    }
                }
                if !aliases.is_empty() && game_checks < max_per_game {
                    // Check the first alias of each surviving class in this space.
                    let mut checked_indices = Vec::new();
                    for (surviving_idx, alias_obj) in aliases {
                        if !checked_indices.contains(&surviving_idx) && game_checks < max_per_game {
                            checked_indices.push(surviving_idx);
                            verify_folded_pair(&game, surviving_idx, alias_obj, 12);
                            checked_folds += 1;
                            game_checks += 1;
                        }
                    }
                }
                let pick = rng.gen_range(0..after);
                game.step(pick).unwrap();
            }
        }
    }
    eprintln!(
        "soundness_oracle_on_curated_matchups: verified {checked_folds} folded pairs; \
         default-mode fold share {folded_decisions}/{decisions} ({:.2}%), \
         mean actions {:.3} -> {:.3}",
        100.0 * folded_decisions as f64 / decisions.max(1) as f64,
        actions_before as f64 / decisions.max(1) as f64,
        actions_after as f64 / decisions.max(1) as f64,
    );
    assert!(
        checked_folds >= 40,
        "oracle must exercise folded spaces; only checked {checked_folds}"
    );
}

// ---------------------------------------------------------------------------
// Pass 3: Combat symmetry breaking, block target folding, preview & compound
// normalization.

fn advance_to_step(game: &mut Game, active: PlayerId, target: managym::flow::turn::StepKind) {
    for _ in 0..64 {
        if game.state.turn.active_player == active && game.state.turn.current_step_kind() == target
        {
            return;
        }
        let pass = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|a| matches!(a, Action::PassPriority { .. }))
            .expect("expected PassPriority while advancing to step");
        game.step(pass).unwrap();
    }
    panic!(
        "failed to reach {:?} for {:?}; now at {:?} ({:?})",
        target,
        active,
        game.state.turn.current_step_kind(),
        game.action_space().map(|s| s.kind)
    );
}

fn render_perm(game: &Game, perm: PermanentId) -> managym::experience::ObjectRenderId {
    let permanent = game.state.permanents[perm]
        .as_ref()
        .expect("permanent on battlefield");
    managym::experience::ObjectRenderId {
        entity: permanent.id.0,
        incarnation: permanent.object.generation(),
    }
}

fn explore_declaration_leaves(game: &Game, kind: ActionSpaceKind, out: &mut Vec<Game>) {
    if game.is_game_over() || game.action_space().is_none_or(|space| space.kind != kind) {
        out.push(game.clone());
        return;
    }
    let count = game.action_space().unwrap().actions.len();
    assert!(count > 0, "combat declaration must never yield empty space");
    for idx in 0..count {
        let mut next = game.clone();
        next.step(idx).unwrap();
        explore_declaration_leaves(&next, kind, out);
    }
}

fn declared_attacker_count(game: &Game, from: usize) -> usize {
    for event in &game.state.observation_events[from..] {
        if let managym::flow::event::GameEvent::CombatAttackersDeclared { attackers, .. } = event {
            return attackers.len();
        }
    }
    0
}

fn declared_blocker_counts(game: &Game, from: usize, attacker_count: usize) -> Vec<usize> {
    for event in &game.state.observation_events[from..] {
        if let managym::flow::event::GameEvent::BlockersDeclared { assignments } = event {
            let mut counts: Vec<usize> = assignments.iter().map(|(_, b)| b.len()).collect();
            while counts.len() < attacker_count {
                counts.push(0);
            }
            counts.sort();
            return counts;
        }
    }
    vec![0; attacker_count]
}

#[test]
fn declare_attackers_three_identical_tokens_yields_four_outcomes_not_eight() {
    let entries = [("Plains", 32), ("Gray Ogre", 8)];
    for skip_trivial in [true, false] {
        let mut game = position(&["Plains"], &entries, "Gray Ogre");
        game.skip_trivial = skip_trivial;
        let player = PlayerId(0);
        let mut tokens = Vec::new();
        for _ in 0..3 {
            let id = game.create_token("token.ally", player).unwrap();
            game.state.permanents[id]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
            tokens.push(id);
        }
        game.scenario_refresh_priority().unwrap();
        advance_to_step(
            &mut game,
            player,
            managym::flow::turn::StepKind::DeclareAttackers,
        );
        assert_eq!(
            game.action_space().unwrap().kind,
            ActionSpaceKind::DeclareAttacker
        );

        let events_from = game.state.observation_events.len();
        let mut leaves = Vec::new();
        explore_declaration_leaves(&game, ActionSpaceKind::DeclareAttacker, &mut leaves);
        let mut counts: Vec<usize> = leaves
            .iter()
            .map(|g| {
                // Declined list is cleared once declaration finishes.
                assert!(g
                    .state
                    .combat
                    .as_ref()
                    .is_none_or(|c| c.declined_attackers.is_empty()));
                declared_attacker_count(g, events_from)
            })
            .collect();
        counts.sort();
        assert_eq!(
            counts,
            vec![0, 1, 2, 3],
            "skip_trivial={skip_trivial}: 3 identical tokens must yield 4 paths (0..=3), not 8"
        );
    }

    // Distinguishing one token with a +1/+1 counter keeps 2 * 3 = 6 paths.
    let mut distinguished = position(&["Plains"], &entries, "Gray Ogre");
    let player = PlayerId(0);
    let mut tokens = Vec::new();
    for _ in 0..3 {
        let id = distinguished.create_token("token.ally", player).unwrap();
        distinguished.state.permanents[id]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        tokens.push(id);
    }
    distinguished.state.permanents[tokens[0]]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 1);
    distinguished.scenario_refresh_priority().unwrap();
    advance_to_step(
        &mut distinguished,
        player,
        managym::flow::turn::StepKind::DeclareAttackers,
    );
    let mut leaves = Vec::new();
    explore_declaration_leaves(
        &distinguished,
        ActionSpaceKind::DeclareAttacker,
        &mut leaves,
    );
    assert_eq!(leaves.len(), 6);
}

fn declare_all_attackers_and_advance_to_blockers(game: &mut Game, active: PlayerId) {
    game.scenario_refresh_priority().unwrap();
    advance_to_step(
        game,
        active,
        managym::flow::turn::StepKind::DeclareAttackers,
    );
    while game
        .action_space()
        .is_some_and(|s| s.kind == ActionSpaceKind::DeclareAttacker)
    {
        step_matching(game, |a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    advance_to_step(game, active, managym::flow::turn::StepKind::DeclareBlockers);
}

#[test]
fn declare_blockers_folds_identical_attackers_and_declined_blockers() {
    let entries = [("Plains", 32), ("Gray Ogre", 8)];
    let mut game = position(&["Plains"], &entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);
    for _ in 0..3 {
        let id = game.create_token("token.ally", p0).unwrap();
        game.state.permanents[id]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
    }
    for _ in 0..2 {
        game.create_token("token.ally", p1).unwrap();
    }
    declare_all_attackers_and_advance_to_blockers(&mut game, p0);
    assert_eq!(
        game.action_space().unwrap().kind,
        ActionSpaceKind::DeclareBlocker
    );

    // 3 identical unblocked attackers fold to 1 block offer (+ Decline = 2 actions),
    // with the other 2 attackers recorded as aliases on action 0.
    let space = game.action_space().unwrap();
    assert_eq!(space.actions.len(), 2);
    assert_eq!(game.action_aliases().len(), 2);
    assert!(game.action_aliases().iter().all(|&(idx, _)| idx == 0));

    // Branch A: first blocker declines -> second blocker is suppressed & skipped.
    let mut decline_branch = game.clone();
    let decline_events_from = decline_branch.state.observation_events.len();
    let decline_idx = decline_branch
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|a| matches!(a, Action::DeclareBlocker { attacker: None, .. }))
        .unwrap();
    decline_branch.step(decline_idx).unwrap();
    assert_ne!(
        decline_branch.action_space().unwrap().kind,
        ActionSpaceKind::DeclareBlocker
    );
    assert!(decline_branch
        .state
        .combat
        .as_ref()
        .is_none_or(|c| c.declined_blockers.is_empty()));
    assert_eq!(
        declared_blocker_counts(&decline_branch, decline_events_from, 3),
        vec![0, 0, 0]
    );

    // Branch B: first blocker blocks canonical attacker -> that attacker is now
    // blocked (marked by census), while the remaining 2 unblocked attackers still
    // fold together, so second blocker sees 2 block targets + Decline = 3 actions.
    let mut block_branch = game.clone();
    block_branch.step(0).unwrap();
    assert_eq!(
        block_branch.action_space().unwrap().kind,
        ActionSpaceKind::DeclareBlocker
    );
    assert_eq!(block_branch.action_space().unwrap().actions.len(), 3);
    assert_eq!(block_branch.action_aliases().len(), 1);
    assert_eq!(block_branch.action_aliases()[0].0, 1);

    // With no attack-count reader, entering attacking and declaring an
    // attack give equivalent attackers for this block decision.
    let mut mixed = game.clone();
    let first_attacker = mixed.state.combat.as_ref().unwrap().attack_targets[0].0;
    let first_obj = mixed.permanent_object(first_attacker).unwrap();
    mixed
        .state
        .turn
        .attacks_this_turn
        .retain(|(obj, _)| *obj != first_obj);
    let other_attacker = mixed.state.combat.as_ref().unwrap().attack_targets[1].0;
    let other_obj = mixed.permanent_object(other_attacker).unwrap();
    assert!(mixed.interchangeable(first_obj, other_obj));
}

#[test]
fn declare_blockers_menace_and_must_block_never_empty_after_decline() {
    let entries = [("Mountain", 24), ("Boggart Brute", 8), ("Gray Ogre", 8)];
    let mut game = position(&["Mountain"], &entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);
    let brute = game
        .scenario_force_battlefield(p0, "Boggart Brute", true)
        .unwrap();
    for _ in 0..3 {
        game.create_token("token.ally", p1).unwrap();
    }
    grant_must_be_blocked(&mut game, p0, brute);
    declare_all_attackers_and_advance_to_blockers(&mut game, p0);

    // Exhaust every reachable blocker path: never empty, and every leaf satisfies
    // Menace + MustBeBlocked with zero duplicate blocker-count branches (exact
    // leaves: 2 blockers and 3 blockers, no dedup needed).
    let mut leaves = Vec::new();
    explore_declaration_leaves(&game, ActionSpaceKind::DeclareBlocker, &mut leaves);
    let mut blocker_counts: Vec<usize> = leaves
        .iter()
        .map(|g| g.state.combat.as_ref().unwrap().attacker_to_blockers[&brute].len())
        .collect();
    blocker_counts.sort();
    assert_eq!(blocker_counts, vec![2, 3]);
}

#[test]
fn declare_blockers_must_be_blocked_and_menace_have_no_duplicate_branches() {
    let entries = [("Mountain", 24), ("Boggart Brute", 8), ("Gray Ogre", 8)];
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);

    // 1. MustBeBlocked attacker vs 2 identical blockers, then 3 identical blockers:
    //    exact leaves [1, 2] and [1, 2, 3] with zero duplicate 1-blocker outcomes.
    for blocker_count in [2usize, 3] {
        let mut game = position(&["Mountain"], &entries, "Gray Ogre");
        let ogre = game
            .scenario_force_battlefield(p0, "Gray Ogre", true)
            .unwrap();
        for _ in 0..blocker_count {
            game.create_token("token.ally", p1).unwrap();
        }
        grant_must_be_blocked(&mut game, p0, ogre);
        declare_all_attackers_and_advance_to_blockers(&mut game, p0);

        let events_from = game.state.observation_events.len();
        let mut leaves = Vec::new();
        explore_declaration_leaves(&game, ActionSpaceKind::DeclareBlocker, &mut leaves);
        let mut counts: Vec<usize> = leaves
            .iter()
            .map(|g| declared_blocker_counts(g, events_from, 1).into_iter().sum())
            .collect();
        counts.sort();
        let expected: Vec<usize> = (1..=blocker_count).collect();
        assert_eq!(
            counts, expected,
            "MustBeBlocked with {blocker_count} identical blockers must emit no duplicate branches"
        );
    }

    // 2. Menace-only attacker (no MustBeBlocked) vs 3 identical blockers:
    //    exact leaves [0, 2, 3] with zero duplicate 2-blocker outcomes.
    {
        let mut game = position(&["Mountain"], &entries, "Gray Ogre");
        game.scenario_force_battlefield(p0, "Boggart Brute", true)
            .unwrap();
        for _ in 0..3 {
            game.create_token("token.ally", p1).unwrap();
        }
        declare_all_attackers_and_advance_to_blockers(&mut game, p0);

        let events_from = game.state.observation_events.len();
        let mut leaves = Vec::new();
        explore_declaration_leaves(&game, ActionSpaceKind::DeclareBlocker, &mut leaves);
        let mut counts: Vec<usize> = leaves
            .iter()
            .map(|g| declared_blocker_counts(g, events_from, 1).into_iter().sum())
            .collect();
        counts.sort();
        assert_eq!(counts, vec![0, 2, 3]);
    }

    // 3. Mixed blockers in asking order [token A, Gray Ogre, token B] facing a
    //    MustBeBlocked attacker: preserves the distinct "only Ogre blocks"
    //    outcome while pruning the duplicate "(token B only)" branch.
    //    blockers_to_declare is popped from the back, so creating [token B,
    //    Gray Ogre, token A] asks token A, then Gray Ogre, then token B.
    {
        let mut game = position(&["Mountain"], &entries, "Gray Ogre");
        let attacker = game
            .scenario_force_battlefield(p0, "Gray Ogre", true)
            .unwrap();
        let _tok_b = game.create_token("token.ally", p1).unwrap();
        let ogre_blk = game
            .scenario_force_battlefield(p1, "Gray Ogre", true)
            .unwrap();
        let ogre_blk_render = render_perm(&game, ogre_blk);
        let _tok_a = game.create_token("token.ally", p1).unwrap();
        grant_must_be_blocked(&mut game, p0, attacker);
        declare_all_attackers_and_advance_to_blockers(&mut game, p0);

        let events_from = game.state.observation_events.len();
        let mut leaves = Vec::new();
        explore_declaration_leaves(&game, ActionSpaceKind::DeclareBlocker, &mut leaves);
        // Distinct legal multisets of (tokens_blocking, ogre_blocking):
        // (0, true), (1, false), (1, true), (2, false), (2, true) — 5 total, no duplicates.
        let mut outcomes: Vec<(usize, bool)> = leaves
            .iter()
            .map(|g| {
                let mut blockers = Vec::new();
                for event in &g.state.observation_events[events_from..] {
                    if let managym::flow::event::GameEvent::BlockersDeclared { assignments } = event
                    {
                        for (_, assigned) in assignments {
                            blockers.extend(assigned.iter().copied());
                        }
                        break;
                    }
                }
                let has_ogre = blockers
                    .iter()
                    .any(|&b| managym::experience::ObjectRenderId::from(b) == ogre_blk_render);
                let token_count = blockers.len() - usize::from(has_ogre);
                (token_count, has_ogre)
            })
            .collect();
        outcomes.sort();
        assert_eq!(
            outcomes,
            vec![(0, true), (1, false), (1, true), (2, false), (2, true)]
        );
    }
}

#[test]
fn published_decision_seam_clears_aliases_with_action_space() {
    let entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let mut game = position(&[], &entries, "Mountain");
    game.scenario_force_card_in_hand(PlayerId(0), "Mountain")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    game.enable_presentation();
    assert!(
        !game.action_aliases().is_empty(),
        "identical Mountains in hand must populate aliases"
    );

    // Clearing published decision clears both space and aliases.
    let mut cleared = game.clone();
    cleared.clear_published_decision();
    assert!(cleared.action_space().is_none());
    assert!(cleared.action_aliases().is_empty());

    // Applying a search action (playing a Mountain) updates the published
    // decision cleanly and presentation cuts carry neither space nor aliases.
    let offers = game.decision_surface().unwrap();
    let play_offer = offers
        .projection()
        .offers
        .iter()
        .find(|o| o.verb == DecisionVerb::PlayLand)
        .unwrap();
    game.apply_offer_submission(
        &offers,
        &DecisionSubmission {
            offer_id: play_offer.id,
        },
    )
    .unwrap();
    let positions = game.take_presentation_positions();
    assert!(!positions.is_empty());
    for pos in &positions {
        assert!(pos.action_space().is_none());
        assert!(pos.action_aliases().is_empty());
    }
}

#[test]
fn combat_preview_normalizes_combat_plans() {
    use managym::flow::decision_group::{
        DecisionAddress, DecisionChoice, DecisionOutcome, PlannedBlock,
    };

    let entries = [("Mountain", 24), ("Boggart Brute", 8), ("Gray Ogre", 8)];
    for skip_trivial in [true, false] {
        // 1. Attack normalization: 3 identical tokens, draft only the last-asked
        //    token or the 2nd & 3rd asked tokens.
        let mut game = position(&["Mountain"], &entries, "Gray Ogre");
        game.skip_trivial = skip_trivial;
        let p0 = PlayerId(0);
        let p1 = PlayerId(1);
        let mut tokens = Vec::new();
        for _ in 0..3 {
            let id = game.create_token("token.ally", p0).unwrap();
            game.state.permanents[id]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
            tokens.push(id);
        }
        game.scenario_refresh_priority().unwrap();
        advance_to_step(
            &mut game,
            p0,
            managym::flow::turn::StepKind::DeclareAttackers,
        );

        // Preview drafting only tokens[0] (the LAST-asked token).
        let frame = game.semantic_decision_frame().unwrap();
        let addr0 = DecisionAddress {
            viewer: p0.0,
            revision: frame.revision,
            fingerprint: frame.fingerprint.clone(),
        };
        let events_from = game.state.observation_events.len();
        let plan_one = DecisionChoice::DeclareAttackers {
            attackers: vec![render_perm(&game, tokens[0]).into()],
        };
        let preview_one = game.preview(Some(&addr0), &plan_one).unwrap();
        assert!(
            preview_one.refused.is_none(),
            "skip_trivial={skip_trivial}: {:?}",
            preview_one.refused
        );
        let Some(DecisionOutcome::DeclareAttackers { attackers: dec_one }) = &preview_one.outcome
        else {
            panic!("expected DeclareAttackers outcome");
        };
        assert_eq!(dec_one.len(), 1);
        let mut followed = game.clone();
        for step in &preview_one.steps {
            followed.step(step.action_index).unwrap();
        }
        assert_eq!(declared_attacker_count(&followed, events_from), 1);

        // Preview drafting tokens[0] and tokens[1] (2nd & 3rd asked).
        let plan_two = DecisionChoice::DeclareAttackers {
            attackers: vec![
                render_perm(&game, tokens[0]).into(),
                render_perm(&game, tokens[1]).into(),
            ],
        };
        let preview_two = game.preview(Some(&addr0), &plan_two).unwrap();
        assert!(preview_two.refused.is_none(), "{:?}", preview_two.refused);
        let Some(DecisionOutcome::DeclareAttackers { attackers: dec_two }) = &preview_two.outcome
        else {
            panic!("expected DeclareAttackers outcome");
        };
        assert_eq!(dec_two.len(), 2);

        let addresses: Vec<_> = frame
            .object_candidates
            .iter()
            .map(|address| (address.offer_id, address.role, address.candidate_id))
            .collect();
        assert_eq!(addresses, [(0, 1, 0), (0, 1, 1), (0, 1, 2)]);

        // 2. Blocker normalization: 2 identical attackers, 3 identical blockers.
        let mut bgame = position(&["Mountain"], &entries, "Gray Ogre");
        bgame.skip_trivial = skip_trivial;
        let mut att = Vec::new();
        for _ in 0..2 {
            let id = bgame.create_token("token.ally", p0).unwrap();
            bgame.state.permanents[id]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
            att.push(id);
        }
        let mut blk = Vec::new();
        for _ in 0..3 {
            blk.push(bgame.create_token("token.ally", p1).unwrap());
        }
        declare_all_attackers_and_advance_to_blockers(&mut bgame, p0);

        // Split-block drafted on non-canonical blockers (blk[1] -> att[0], blk[0] -> att[1]),
        // skipping blk[2] (first asked) and naming folded attacker att[0] first!
        let bframe = bgame.semantic_decision_frame().unwrap();
        let baddr = DecisionAddress {
            viewer: p1.0,
            revision: bframe.revision,
            fingerprint: bframe.fingerprint.clone(),
        };
        let bevents_from = bgame.state.observation_events.len();
        let split_plan = DecisionChoice::DeclareBlockers {
            blocks: vec![
                PlannedBlock {
                    blocker: render_perm(&bgame, blk[1]),
                    attacker: render_perm(&bgame, att[0]),
                },
                PlannedBlock {
                    blocker: render_perm(&bgame, blk[0]),
                    attacker: render_perm(&bgame, att[1]),
                },
            ],
        };
        let split_preview = bgame.preview(Some(&baddr), &split_plan).unwrap();
        assert!(
            split_preview.refused.is_none(),
            "skip_trivial={skip_trivial}: {:?}",
            split_preview.refused
        );
        let mut split_follow = bgame.clone();
        for step in &split_preview.steps {
            split_follow.step(step.action_index).unwrap();
        }
        assert_eq!(
            declared_blocker_counts(&split_follow, bevents_from, 2),
            vec![1, 1],
            "split block must stay split across both identical attackers"
        );

        // Double-block drafted on folded attacker att[0] using last two blockers (blk[1], blk[0]).
        let double_plan = DecisionChoice::DeclareBlockers {
            blocks: vec![
                PlannedBlock {
                    blocker: render_perm(&bgame, blk[1]),
                    attacker: render_perm(&bgame, att[0]),
                },
                PlannedBlock {
                    blocker: render_perm(&bgame, blk[0]),
                    attacker: render_perm(&bgame, att[0]),
                },
            ],
        };
        let double_preview = bgame.preview(Some(&baddr), &double_plan).unwrap();
        assert!(
            double_preview.refused.is_none(),
            "skip_trivial={skip_trivial}: {:?}",
            double_preview.refused
        );
        let mut double_follow = bgame.clone();
        for step in &double_preview.steps {
            double_follow.step(step.action_index).unwrap();
        }
        assert_eq!(
            declared_blocker_counts(&double_follow, bevents_from, 2),
            vec![0, 2],
            "double block on folded attacker must stay paired on one canonical attacker"
        );
    }

    // 3. Two identical Menace attackers + 2 identical blockers: drafting a
    //    double-block on the folded Menace attacker succeeds!
    let mut mgame = position(&["Mountain"], &entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);
    let m0 = mgame
        .scenario_force_battlefield(p0, "Boggart Brute", true)
        .unwrap();
    let _m1 = mgame
        .scenario_force_battlefield(p0, "Boggart Brute", true)
        .unwrap();
    let b0 = mgame.create_token("token.ally", p1).unwrap();
    let b1 = mgame.create_token("token.ally", p1).unwrap();
    declare_all_attackers_and_advance_to_blockers(&mut mgame, p0);
    // m1 was declared first, so m0 is the folded Menace attacker.
    let mframe = mgame.semantic_decision_frame().unwrap();
    let maddr = DecisionAddress {
        viewer: p1.0,
        revision: mframe.revision,
        fingerprint: mframe.fingerprint.clone(),
    };
    let mevents_from = mgame.state.observation_events.len();
    let mplan = DecisionChoice::DeclareBlockers {
        blocks: vec![
            PlannedBlock {
                blocker: render_perm(&mgame, b0),
                attacker: render_perm(&mgame, m0),
            },
            PlannedBlock {
                blocker: render_perm(&mgame, b1),
                attacker: render_perm(&mgame, m0),
            },
        ],
    };
    let mpreview = mgame.preview(Some(&maddr), &mplan).unwrap();
    assert!(mpreview.refused.is_none(), "{:?}", mpreview.refused);
    let mut mfollow = mgame.clone();
    for step in &mpreview.steps {
        mfollow.step(step.action_index).unwrap();
    }
    assert_eq!(
        declared_blocker_counts(&mfollow, mevents_from, 2),
        vec![0, 2]
    );
}

#[test]
fn london_mulligan_bottom_putting_folds_duplicates_and_skips_seven_identical() {
    use std::collections::BTreeSet;

    // 1. Mixed hand with duplicates: bottom-putting folds identical cards into
    //    one SelectCard offer per distinct card, exposing the rest as aliases.
    let mixed = deck(&[("Forest", 20), ("Llanowar Elves", 20)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", mixed.clone()),
            PlayerConfig::new("p1", mixed),
        ],
        213,
        true,
    );
    game.step(1).unwrap(); // Seat 0 mulligans.
    game.step(0).unwrap(); // Seat 1 keeps.

    let hand = game.state.zones.zone_objects(ZoneType::Hand, PlayerId(0));
    assert_eq!(hand.len(), 7);
    let distinct_names: BTreeSet<&str> = hand
        .iter()
        .map(|&obj| game.state[obj].name.as_str())
        .collect();
    assert!(
        distinct_names.len() < 7,
        "mixed hand must contain duplicate cards to test folding"
    );

    let space = game.action_space().unwrap();
    assert_eq!(space.player, Some(PlayerId(0)));
    assert!(space
        .actions
        .iter()
        .all(|a| matches!(a, Action::SelectCard { .. })));
    assert_eq!(space.actions.len(), distinct_names.len());
    assert_eq!(space.actions.len() + game.action_aliases().len(), 7);

    let decision = game.decision(Some(PlayerId(0))).expect("active decision");
    assert_eq!(decision.offers.len(), distinct_names.len());
    let total_covered: usize = decision.offers.iter().map(|o| 1 + o.aliases.len()).sum();
    assert_eq!(total_covered, 7);

    // Selecting one folded card bottoms it and moves to the next keep/mulligan decision.
    game.step(0).unwrap();
    assert_eq!(
        game.state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(0))
            .len(),
        6
    );
    assert_eq!(game.action_space().unwrap().kind, ActionSpaceKind::Modal);

    // 2. Seven identical cards with skip_trivial=true: folds to one legal
    //    SelectCard and auto-skips straight to the next keep/mulligan decision.
    let mono = deck(&[("Mountain", 40)]);
    let mut skipped = Game::new(
        vec![
            PlayerConfig::new("p0", mono.clone()),
            PlayerConfig::new("p1", mono.clone()),
        ],
        213,
        true,
    );
    skipped.step(1).unwrap(); // Seat 0 mulligans.
    skipped.step(0).unwrap(); // Seat 1 keeps; seat 0's 7-Mountain bottom skips automatically.
    assert_eq!(
        skipped
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(0))
            .len(),
        6
    );
    assert_eq!(skipped.action_space().unwrap().kind, ActionSpaceKind::Modal);

    // 3. Seven identical cards with skip_trivial=false: exposes 1 SelectCard
    //    offer with 6 aliases.
    let mut unskipped = Game::new(
        vec![
            PlayerConfig::new("p0", mono.clone()),
            PlayerConfig::new("p1", mono),
        ],
        213,
        false,
    );
    unskipped.step(1).unwrap();
    unskipped.step(0).unwrap();
    let unskipped_space = unskipped.action_space().unwrap();
    assert_eq!(unskipped_space.actions.len(), 1);
    assert!(matches!(
        unskipped_space.actions[0],
        Action::SelectCard { .. }
    ));
    assert_eq!(unskipped.action_aliases().len(), 6);
    let unskipped_decision = unskipped
        .decision(Some(PlayerId(0)))
        .expect("active unskipped bottom decision");
    assert_eq!(unskipped_decision.offers.len(), 1);
    assert_eq!(unskipped_decision.offers[0].aliases.len(), 6);
}

#[test]
fn decision_group_exposes_offer_aliases_and_normalizes_combat_submit() {
    use managym::flow::decision_group::{DecisionChoice, DecisionOutcome, PlannedBlock};

    // 1. DecisionOffer.aliases mirrors folded payment offers and omits empty aliases in JSON.
    let entries = [
        ("Kyoshi Village", 4),
        ("Plains", 24),
        ("Youthful Knight", 12),
    ];
    let mut pay_game = position(
        &["Kyoshi Village", "Plains", "Plains", "Plains"],
        &entries,
        "Youthful Knight",
    );
    cast_first(&mut pay_game);
    let decision = pay_game
        .decision(Some(PlayerId(0)))
        .expect("active payment decision");
    assert_eq!(decision.offers.len(), 3);
    assert!(decision.offers[0].aliases.is_empty());
    assert_eq!(decision.offers[1].aliases.len(), 2);
    assert!(decision.offers[2].aliases.is_empty());
    let json_val = serde_json::to_value(&decision).unwrap();
    assert!(json_val["offers"][0].get("aliases").is_none());
    assert_eq!(
        json_val["offers"][1]["aliases"].as_array().unwrap().len(),
        2
    );
    assert!(json_val["offers"][2].get("aliases").is_none());

    // 2. Game::submit on grouped DeclareAttackers normalizes a non-canonical
    //    subset (only the last-asked of 3 identical tokens).
    let combat_entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let mut atk_game = position(&["Mountain"], &combat_entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);
    let tokens: Vec<_> = (0..3)
        .map(|_| create_ready_token(&mut atk_game, p0))
        .collect();
    atk_game.scenario_refresh_priority().unwrap();
    advance_to_step(
        &mut atk_game,
        p0,
        managym::flow::turn::StepKind::DeclareAttackers,
    );
    let atk_decision = atk_game.decision(Some(p0)).expect("attackers group");
    let atk_events_from = atk_game.state.observation_events.len();
    let atk_choice = DecisionChoice::DeclareAttackers {
        attackers: vec![render_perm(&atk_game, tokens[0]).into()],
    };
    let atk_preview = atk_game
        .submit(Some(&atk_decision.address), &atk_choice)
        .expect("grouped attack submit normalizes non-canonical subset");
    assert!(atk_preview.complete && atk_preview.refused.is_none());
    match atk_preview.outcome {
        Some(DecisionOutcome::DeclareAttackers { attackers }) => assert_eq!(attackers.len(), 1),
        other => panic!("unexpected outcome: {other:?}"),
    }
    assert_eq!(declared_attacker_count(&atk_game, atk_events_from), 1);

    // 3. Game::submit on grouped DeclareBlockers normalizes split blocks over
    //    non-canonical blockers and a folded attacker alias.
    let mut blk_game = position(&["Mountain"], &combat_entries, "Gray Ogre");
    let att: Vec<_> = (0..2)
        .map(|_| create_ready_token(&mut blk_game, p0))
        .collect();
    let blk: Vec<_> = (0..3)
        .map(|_| blk_game.create_token("token.ally", p1).unwrap())
        .collect();
    declare_all_attackers_and_advance_to_blockers(&mut blk_game, p0);
    let blk_decision = blk_game.decision(Some(p1)).expect("blockers group");
    let blk_events_from = blk_game.state.observation_events.len();
    let blk_choice = DecisionChoice::DeclareBlockers {
        blocks: vec![
            PlannedBlock {
                blocker: render_perm(&blk_game, blk[1]),
                attacker: render_perm(&blk_game, att[0]),
            },
            PlannedBlock {
                blocker: render_perm(&blk_game, blk[0]),
                attacker: render_perm(&blk_game, att[1]),
            },
        ],
    };
    let blk_preview = blk_game
        .submit(Some(&blk_decision.address), &blk_choice)
        .expect("grouped blocker submit normalizes aliases");
    assert!(blk_preview.complete && blk_preview.refused.is_none());
    assert_eq!(
        declared_blocker_counts(&blk_game, blk_events_from, 2),
        vec![1, 1]
    );
}

#[test]
fn declare_blocker_offer_source_and_aliases_name_folded_attackers() {
    use managym::experience::SubjectRef;

    let entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let mut game = position(&["Mountain"], &entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);
    let attackers: Vec<_> = (0..2).map(|_| create_ready_token(&mut game, p0)).collect();
    let blocker = game
        .scenario_force_battlefield(p1, "Gray Ogre", true)
        .unwrap();
    declare_all_attackers_and_advance_to_blockers(&mut game, p0);

    let decision = game.decision(Some(p1)).expect("blocker decision");
    let block_offers: Vec<_> = decision
        .offers
        .iter()
        .filter(|o| o.label.starts_with("Block "))
        .collect();
    assert_eq!(block_offers.len(), 1);
    let offer = block_offers[0];
    let attacker_refs: std::collections::BTreeSet<_> = attackers
        .iter()
        .map(|&a| {
            let r = render_perm(&game, a);
            (r.entity, r.incarnation)
        })
        .collect();
    let blocker_render = render_perm(&game, blocker);
    let source_render = match offer.source {
        Some(SubjectRef::Object { id }) => id,
        other => panic!("expected Object SubjectRef source, got {other:?}"),
    };
    assert_ne!(
        source_render, blocker_render,
        "DeclareBlocker offer source must name the canonical attacker, not the blocker"
    );
    assert_eq!(offer.aliases.len(), 1);
    let alias_render = match offer.aliases[0] {
        SubjectRef::Object { id } => id,
        other => panic!("expected Object SubjectRef alias, got {other:?}"),
    };
    let combined: std::collections::BTreeSet<_> = [source_render, alias_render]
        .into_iter()
        .map(|r| (r.entity, r.incarnation))
        .collect();
    assert_eq!(combined, attacker_refs);
}

#[test]
fn combat_describe_respects_committed_declines_for_blockers_and_attackers() {
    use managym::flow::decision_group::DecisionSpec;

    let entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);

    // 1. Blockers MustBeBlocked repro:
    //    Attackers: A1, A2 (MustBeBlocked), A3 (ordinary).
    //    Blockers asked in order: [Token1, Ogre1, Ogre2, Token2]
    //    (created in reverse because blockers_to_declare pops from the back).
    {
        let mut game = position(&["Mountain"], &entries, "Gray Ogre");
        let a1 = game
            .scenario_force_battlefield(p0, "Gray Ogre", true)
            .unwrap();
        let a2 = game
            .scenario_force_battlefield(p0, "Gray Ogre", true)
            .unwrap();
        let a3 = game
            .scenario_force_battlefield(p0, "Gray Ogre", true)
            .unwrap();
        grant_must_be_blocked(&mut game, p0, a1);
        grant_must_be_blocked(&mut game, p0, a2);

        let token2 = game.create_token("token.ally", p1).unwrap();
        let ogre2 = game
            .scenario_force_battlefield(p1, "Gray Ogre", true)
            .unwrap();
        let ogre1 = game
            .scenario_force_battlefield(p1, "Gray Ogre", true)
            .unwrap();
        let token1 = game.create_token("token.ally", p1).unwrap();

        declare_all_attackers_and_advance_to_blockers(&mut game, p0);

        let r_a1 = render_perm(&game, a1);
        let r_a2 = render_perm(&game, a2);
        let r_a3 = render_perm(&game, a3);
        let r_tok1 = render_perm(&game, token1);
        let r_tok2 = render_perm(&game, token2);
        let r_ogre1 = render_perm(&game, ogre1);
        let r_ogre2 = render_perm(&game, ogre2);

        // Before any committed decline: all four blockers are declarable and
        // uncommitted copies stay symmetric (none forced to block).
        let before = game.decision(Some(p1)).expect("initial blockers decision");
        match &before.spec {
            DecisionSpec::DeclareBlockers { declarable, .. } => {
                assert_eq!(declarable.len(), 4);
                assert_eq!(declarable[0].item, r_tok1);
                assert!(declarable.iter().any(|b| b.item == r_tok2));
                assert!(declarable.iter().all(|b| !b.must_block));
            }
            other => panic!("expected DeclareBlockers, got {other:?}"),
        }

        // Raw-decline Token1: Token2 is now suppressed by combat.declined_blockers.
        step_matching(
            &mut game,
            |a| matches!(a, Action::DeclareBlocker { blocker, attacker: None, .. } if *blocker == token1),
        );

        // Now Ogre1 is asked: its live offers allow only blocking A1 or A2 (no decline, no A3).
        let live_targets: Vec<Option<PermanentId>> = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .map(|a| match a {
                Action::DeclareBlocker { attacker, .. } => *attacker,
                other => panic!("unexpected action {other:?}"),
            })
            .collect();
        assert!(!live_targets.contains(&None));
        assert!(!live_targets.contains(&Some(a3)));

        // env.decision() must agree: Token2 absent, Ogre1 and Ogre2 both have
        // must_block=true and can_block=[A1, A2] (no A3).
        let after = game
            .decision(Some(p1))
            .expect("mid-declaration blockers decision");
        match &after.spec {
            DecisionSpec::DeclareBlockers { declarable, .. } => {
                let ids: Vec<_> = declarable.iter().map(|b| b.item).collect();
                assert_eq!(ids, vec![r_ogre1, r_ogre2]);
                assert!(!ids.contains(&r_tok2));
                let ogre1_item = &declarable[0];
                assert!(ogre1_item.must_block);
                assert_eq!(ogre1_item.can_block.len(), 2);
                assert!(ogre1_item.can_block.contains(&r_a1));
                assert!(ogre1_item.can_block.contains(&r_a2));
                assert!(!ogre1_item.can_block.contains(&r_a3));
                let ogre2_item = &declarable[1];
                assert!(ogre2_item.must_block);
                assert!(!ogre2_item.can_block.contains(&r_a3));
            }
            other => panic!("expected DeclareBlockers, got {other:?}"),
        }
    }

    // 2. Attackers repro: [Token1, Ogre1, Token2] -> raw-decline Token1 ->
    //    Token2 omitted from declarable; and [Token1, Token2] with skip_trivial=false
    //    -> raw-decline Token1 -> decision drops to Single (describe returns None).
    {
        let mut game = position(&["Mountain"], &entries, "Gray Ogre");
        let token2 = create_ready_token(&mut game, p0);
        let ogre1 = game
            .scenario_force_battlefield(p0, "Gray Ogre", true)
            .unwrap();
        let token1 = create_ready_token(&mut game, p0);
        game.scenario_refresh_priority().unwrap();
        advance_to_step(
            &mut game,
            p0,
            managym::flow::turn::StepKind::DeclareAttackers,
        );

        let r_ogre1 = render_perm(&game, ogre1);
        let r_tok2 = render_perm(&game, token2);

        step_matching(
            &mut game,
            |a| matches!(a, Action::DeclareAttacker { permanent, attack: None, .. } if *permanent == token1),
        );

        let after = game
            .decision(Some(p0))
            .expect("mid-declaration attackers decision");
        match &after.spec {
            DecisionSpec::DeclareAttackers { declarable, .. } => {
                let ids: Vec<_> = declarable.iter().map(|a| a.item).collect();
                assert_eq!(ids, vec![r_ogre1]);
                assert!(!ids.contains(&r_tok2));
            }
            other => panic!("expected DeclareAttackers, got {other:?}"),
        }
    }

    {
        let mut game = position_with_skip(&["Mountain"], &entries, "Gray Ogre", false);
        let _token2 = create_ready_token(&mut game, p0);
        let token1 = create_ready_token(&mut game, p0);
        game.scenario_refresh_priority().unwrap();
        advance_to_step(
            &mut game,
            p0,
            managym::flow::turn::StepKind::DeclareAttackers,
        );

        step_matching(
            &mut game,
            |a| matches!(a, Action::DeclareAttacker { permanent, attack: None, .. } if *permanent == token1),
        );

        // Only suppressed Token2 remains -> describe returns None -> Single.
        let after = game
            .decision(Some(p0))
            .expect("forced-decline remaining attacker");
        assert!(
            matches!(after.spec, DecisionSpec::Single),
            "expected Single when all remaining attackers are suppressed, got {:?}",
            after.spec
        );
    }
}

#[test]
fn lands_that_paid_a_resolved_spell_stay_interchangeable() {
    let entries = [("Mountain", 24), ("Forest", 8), ("Gray Ogre", 8)];
    let mut game = position(
        &[
            "Mountain", "Mountain", "Mountain", "Mountain", "Mountain", "Mountain", "Mountain",
            "Mountain", "Forest",
        ],
        &entries,
        "Gray Ogre",
    );
    game.scenario_force_card_in_hand(PlayerId(0), "Gray Ogre")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);
    while game
        .action_space()
        .is_some_and(|space| space.kind != ActionSpaceKind::Priority)
    {
        game.step(0).unwrap();
    }
    pass_until(&mut game, |game| game.state.stack_objects.is_empty());
    assert!(
        game.state
            .spell_lki
            .values()
            .any(|spell| !spell.spent.mana().is_empty()),
        "the resolved spell keeps its receipt"
    );
    // The paying Mountains untap as if a new turn began; nothing still
    // refers to the resolved spell, so they fold with those that never paid.
    for permanent in game.state.permanents.iter_mut().flatten() {
        permanent.tapped = false;
    }
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);
    let actions = &game.action_space().unwrap().actions;
    let tap_names: Vec<String> = actions
        .iter()
        .filter_map(|a| match a {
            Action::TapForMana { permanent, .. } => {
                let obj = game.permanent_object(*permanent).unwrap();
                Some(game.state[obj].name.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(tap_names, ["Mountain", "Forest"]);
    assert_eq!(game.action_aliases().len(), 7);
}

#[test]
fn unrelated_turn_history_preserves_interchangeability() {
    let entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let mut game = position(&["Mountain", "Mountain"], &entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let lands = game.state.zones.zone_objects(ZoneType::Battlefield, p0);
    let (left, right) = (lands[0], lands[1]);
    let left_id = game.state.permanent_of(left).unwrap();

    let permanent = game.state.permanents[left_id].as_mut().unwrap();
    permanent.tap();
    permanent.tapped = false;
    assert!(game.interchangeable(left, right), "first tap");

    for object in [left, right] {
        let id = game.state.permanent_of(object).unwrap();
        game.state.permanents[id]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::PlusOnePlusOne, 1);
    }
    game.state
        .turn
        .record_counter_put(left, p0, CounterKind::PlusOnePlusOne);
    assert!(
        game.interchangeable(left, right),
        "equal counters with different history"
    );

    let history = &mut game.state.permanents[left_id].as_mut().unwrap().history;
    history.record_taken();
    assert!(game.interchangeable(left, right), "damage taken");

    let history = &mut game.state.permanents[left_id].as_mut().unwrap().history;
    history.record_dealt();
    history.record_dealt_combat();
    assert!(game.interchangeable(left, right), "damage dealt");

    let other_id = game
        .scenario_force_battlefield(p0, "Gray Ogre", false)
        .unwrap();
    let other = game.permanent_object(other_id).unwrap();
    game.state.turn.damage_pairs.record(left, other);
    assert!(game.interchangeable(left, right), "damage pair");

    game.state.turn.record_attack(left);
    assert!(game.interchangeable(left, right), "attack count");
    game.state.turn.record_crew(left, other);
    assert!(game.interchangeable(left, right), "crew history");
    game.state.permanents[left_id].as_mut().unwrap().entry_turn = game.state.turn.turn_number;
    assert!(game.interchangeable(left, right), "turn of entry");
}

#[test]
fn history_reader_in_hand_keeps_its_future_targets_distinct() {
    let entries = [("Swamp", 24), ("Gray Ogre", 12), ("Qutrub Forayer", 4)];
    let p0 = PlayerId(0);
    let mut game = position_with_skip(&[], &entries, "Qutrub Forayer", false);
    advance_to_step(&mut game, p0, managym::flow::turn::StepKind::Main);
    let left = game
        .scenario_force_battlefield(p0, "Gray Ogre", true)
        .unwrap();
    let right = game
        .scenario_force_battlefield(p0, "Gray Ogre", true)
        .unwrap();
    let left_object = game.permanent_object(left).unwrap();
    let right_object = game.permanent_object(right).unwrap();
    assert!(game.interchangeable(left_object, right_object));
    game.state.permanents[left]
        .as_mut()
        .unwrap()
        .history
        .record_taken();
    assert!(!game.interchangeable(left_object, right_object));

    game.state.players[p0.0]
        .mana_pool
        .add(&Mana::parse("BBB"), None);
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);
    pass_until(&mut game, |g| {
        g.action_space().unwrap().kind == ActionSpaceKind::Modal
    });
    step_matching(&mut game, |a| {
        matches!(a, Action::ChooseMode { mode: 0, .. })
    });
    let offers = &game.action_space().unwrap().actions;
    assert!(offers.iter().any(
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == left)
    ));
    assert!(!offers.iter().any(
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == right)
    ));
}

#[test]
fn history_pool_reads_first_tap_before_the_reader_enters() {
    let captain = "Captain America, Living Legend";
    let entries = [("Forest", 24), ("Llanowar Elves", 12), (captain, 4)];
    let p0 = PlayerId(0);
    let mut game = position(&["Forest"], &entries, captain);
    let left = game
        .scenario_force_battlefield(p0, "Llanowar Elves", true)
        .unwrap();
    let right = game
        .scenario_force_battlefield(p0, "Llanowar Elves", true)
        .unwrap();
    let left_object = game.permanent_object(left).unwrap();
    let right_object = game.permanent_object(right).unwrap();
    assert!(game.interchangeable(left_object, right_object));

    let permanent = game.state.permanents[left].as_mut().unwrap();
    permanent.tap();
    permanent.tapped = false;
    assert!(!game.interchangeable(left_object, right_object));

    game.scenario_force_battlefield(p0, captain, true).unwrap();
    assert!(!game.interchangeable(left_object, right_object));
}

#[test]
fn history_folding_is_independent_of_a_closed_opposing_roster() {
    let with_reader = [("Forest", 39), ("Captain America, Living Legend", 1)];
    let without_reader = [("Forest", 39), ("Gray Ogre", 1)];
    let mut previous_offers = None;
    for opposing in [with_reader, without_reader] {
        let mut setup = GameSetup::from(vec![
            PlayerConfig::new("p0", deck(&[("Forest", 40)])),
            PlayerConfig::new("p1", deck(&opposing)),
        ]);
        setup.decklists = DecklistMode::Closed;
        setup.mana_floats = [ManaFloats::All; 2];
        let mut game = Game::new(setup, 487, true);
        while game.action_space().unwrap().kind != ActionSpaceKind::Priority {
            game.step(0).unwrap();
        }
        let p0 = PlayerId(0);
        game.scenario_clear_hand(p0);
        let left = game.scenario_force_battlefield(p0, "Forest", true).unwrap();
        let right = game.scenario_force_battlefield(p0, "Forest", true).unwrap();
        let permanent = game.state.permanents[left].as_mut().unwrap();
        permanent.tap();
        permanent.tapped = false;
        game.scenario_refresh_priority().unwrap();
        let offers = &game.action_space().unwrap().actions;
        for land in [left, right] {
            assert!(offers
                .iter()
                .any(|a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == land)));
        }
        if let Some(previous) = &previous_offers {
            assert_eq!(offers, previous);
        }
        previous_offers = Some(offers.clone());
    }
}

#[test]
fn counter_history_readers_distinguish_counters_put_this_turn() {
    use managym::state::ability::{Ability, Actor, Condition, Effect, TriggerCondition, TurnStep};

    let entries = [("Mountain", 24), ("Gray Ogre", 16)];
    let mut game = position(&["Mountain"], &entries, "Gray Ogre");
    let p0 = PlayerId(0);
    let p1 = PlayerId(1);
    let reader0 = game
        .scenario_force_battlefield(p0, "Gray Ogre", false)
        .unwrap();
    let reader1 = game
        .scenario_force_battlefield(p0, "Gray Ogre", false)
        .unwrap();
    let o0 = game.permanent_object(reader0).unwrap();
    let o1 = game.permanent_object(reader1).unwrap();
    let reader_ability = Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
        intervening_if: Some(Condition::PutCounterOnSourceThisTurn { kind: None }),
        program: vec![Effect::gain_life(1)].into(),
    };
    for (perm, obj) in [(reader0, o0), (reader1, o1)] {
        game.state[obj].abilities.push(reader_ability.clone());
        game.state.permanents[perm]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::PlusOnePlusOne, 1);
    }
    assert!(game.interchangeable(o0, o1));

    // Only one reader had a counter put on it this turn -> distinct end-step
    // trigger behavior.
    game.state
        .turn
        .record_counter_put(o0, p0, CounterKind::PlusOnePlusOne);
    assert!(!game.interchangeable(o0, o1));

    // Both had the same counter put on them by their controller this turn ->
    // interchangeable again.
    game.state
        .turn
        .record_counter_put(o1, p0, CounterKind::PlusOnePlusOne);
    assert!(game.interchangeable(o0, o1));

    // Opponent putting a counter on only one keeps them distinct.
    game.state
        .turn
        .record_counter_put(o0, p1, CounterKind::PlusOnePlusOne);
    assert!(!game.interchangeable(o0, o1));
}

#[test]
fn granted_source_history_reader_distinguishes_combat_damage() {
    use managym::state::{
        ability::{Ability, Actor, Condition, Effect, TriggerCondition, TurnStep},
        card::StaticScope,
        predicate::CardPredicate,
    };

    // Include a source-history reader in the roster for the injected grant.
    let entries = [
        ("Mountain", 24),
        ("Gray Ogre", 15),
        ("Ruric Thar, Magecrusher", 1),
    ];
    let mut game = position(&["Mountain"], &entries, "Gray Ogre");
    let player = PlayerId(0);
    let first = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let second = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let left = game.permanent_object(first).unwrap();
    let right = game.permanent_object(second).unwrap();
    let grantor = game.state.zones.zone_objects(ZoneType::Battlefield, player)[0];
    let grant = StaticAbility::continuous(
        StaticScope::you_control(CardPredicate::creature()),
        None,
        vec![Modification::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: Some(Condition::SourceDealtCombatDamage),
            program: vec![Effect::gain_life(1)].into(),
        }))],
    );

    game.state[grantor].statics.push(grant);
    assert!(game.interchangeable(left, right));
    game.state.permanents[first]
        .as_mut()
        .unwrap()
        .history
        .record_dealt_combat();
    assert!(!game.interchangeable(left, right));

    game.state[grantor].statics.clear();
    assert!(game.interchangeable(left, right));
}

/// More than sixteen watched tokens that differ only by `+1/+1` counters,
/// with the first duplicate at index 8, fold exactly as pairwise `interchangeable` says:
/// first appearance survives and each alias is interchangeable with its rep.
#[test]
fn many_targets_with_distinct_counters_fold_like_the_pairwise_predicate() {
    let entries = [("Mountain", 24), ("Lightning Bolt", 16)];
    let mut game = position(&["Mountain", "Mountain"], &entries, "Lightning Bolt");
    let opponent = PlayerId(1);
    let counts = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 8, 8, 2, 3, 4, 5, 6, 7, 0];
    let mut tokens = Vec::new();
    for &count in &counts {
        let id = game.create_token("token.ally", opponent).unwrap();
        if count > 0 {
            game.state.permanents[id]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, count);
        }
        tokens.push(game.permanent_object(id).unwrap());
    }
    game.scenario_refresh_priority().unwrap();
    cast_first(&mut game);
    assert_eq!(
        game.action_space().unwrap().kind,
        ActionSpaceKind::ChooseTarget
    );

    let surviving: Vec<(usize, ObjectId)> = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| match *a {
            Action::ChooseTarget {
                target: Target::Permanent(perm),
                ..
            } => game
                .permanent_object(perm)
                .filter(|o| tokens.contains(o))
                .map(|o| (i, o)),
            _ => None,
        })
        .collect();

    // Brute-force classes: first appearance in emission order represents.
    let mut reps: Vec<ObjectId> = Vec::new();
    for &token in &tokens {
        if !reps.iter().any(|&rep| game.interchangeable(rep, token)) {
            reps.push(token);
        }
    }
    assert_eq!(reps.len(), 9);
    let surviving_objects: Vec<ObjectId> = surviving.iter().map(|&(_, o)| o).collect();
    assert_eq!(surviving_objects.len(), reps.len());
    for rep in &reps {
        assert!(surviving_objects.contains(rep));
    }

    let aliases = game.action_aliases();
    assert_eq!(aliases.len(), tokens.len() - reps.len());
    for &(index, alias) in aliases {
        let rep = surviving
            .iter()
            .find(|&&(i, _)| i == index)
            .map(|&(_, o)| o)
            .unwrap();
        assert!(game.interchangeable(rep, alias));
        assert!(tokens.iter().position(|&t| t == rep) < tokens.iter().position(|&t| t == alias));
    }
}
