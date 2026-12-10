use crate::state::ability::Actor;
use crate::state::ability::TriggerCondition;
use crate::state::ability::TurnStep;
use std::collections::BTreeSet;

use crate::state::permission::{PlayDuration, PlayTerms};

use super::{
    validate_edit_card, CardDestination, GameStateEdit, GameStateEdit::*, PermanentDestination::*,
    SourceZone,
};
use crate::{
    agent::{
        observation::Observation,
        policy_history::{HistoryReference, HISTORY_LIMIT},
    },
    cards::content_pack::default_content_pack,
    flow::{
        card_capture::{snapshots, CaptureMode, CardCapture},
        cast_permission::PlayGrant,
        combat::{AttackTarget, CombatState},
        game::Game,
        proposed_event::ZoneEntry,
        statistics::{reduce_capture, Statistics},
        trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent, ExileLink},
    },
    state::{
        ability::{AbilitySet, DelayedExpiry, DelayedFrequency},
        binding::ObjectBinding,
        effect::{Affected, EffectDuration, Modification},
        game_object::{AbilitySource, PermanentId, PlayerId},
        permanent::CounterKind,
        player::PlayerConfig,
        zone::ZoneType,
    },
};

const HERO: PlayerId = PlayerId(0);
const OPPONENT: PlayerId = PlayerId(1);

#[test]
fn battlefield_edit_accepts_fixture_fronts_only() {
    let pack = default_content_pack();
    assert!(validate_edit_card(pack, "Kelp Hollow", None).is_ok());
    assert!(validate_edit_card(pack, "Tidal Haven", None)
        .unwrap_err()
        .0
        .ends_with("is not a front-face card"));
}

fn game() -> Game {
    let deck = [
        ("Mountain", 44),
        ("Gray Ogre", 8),
        ("Pacifism", 1),
        ("Gleaming Barrier", 1),
        ("Liliana, Dreadhorde General", 1),
        ("Impact Tremors", 1),
        ("Banishing Light", 1),
        ("Leaves from the Vine", 1),
        ("Lightning Bolt", 1),
    ]
    .map(|(name, count)| (name.to_owned(), count))
    .into_iter()
    .collect::<std::collections::BTreeMap<_, _>>();
    let mut game = Game::new(
        vec![
            PlayerConfig::new("hero", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        7,
        false,
    );
    game.keep_opening_hands();
    game.refresh_priority_actions(HERO);
    game
}

fn put_on_board(game: &mut Game, owner: PlayerId, name: &str) -> PermanentId {
    let card = outside_battlefield(game, owner, name);
    let arrival = game.move_object(card, ZoneType::Battlefield);
    game.lookup_current_permanent(arrival).unwrap()
}

fn observed_id(game: &Game, id: PermanentId) -> i32 {
    game.state.permanents[id].as_ref().unwrap().id.0 as i32
}

fn outside_battlefield(
    game: &Game,
    owner: PlayerId,
    name: &str,
) -> crate::state::game_object::ObjectId {
    [ZoneType::Library, ZoneType::Hand]
        .into_iter()
        .flat_map(|zone| game.state.zones.zone_objects(zone, owner).iter())
        .copied()
        .find(|&object| game.state[object].name == name)
        .expect(name)
}

fn move_card(
    player: PlayerId,
    name: &str,
    zone: Option<SourceZone>,
    attached_to: Option<i32>,
) -> GameStateEdit {
    MoveToBattlefield {
        player: player.0,
        name: name.into(),
        zone,
        controller: None,
        ready: true,
        tapped: false,
        attached_to,
    }
}

fn token(key: &str) -> super::GameStateEdit {
    CreateToken {
        key: key.into(),
        controller: HERO.0,
        ready: true,
        tapped: false,
    }
}

#[test]
fn quiet_entry_installs_static_abilities_and_intrinsic_counters() {
    let mut game = game();
    let watcher = put_on_board(&mut game, HERO, "Impact Tremors");
    let host = put_on_board(&mut game, OPPONENT, "Gray Ogre");
    game.process_game_events();
    assert!(game.eligible_attackers(OPPONENT).is_empty());
    game.state.permanents[host]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    assert!(game.eligible_attackers(OPPONENT).contains(&host));
    for name in [
        "Pacifism",
        "Liliana, Dreadhorde General",
        "Leaves from the Vine",
    ] {
        let card = outside_battlefield(&game, HERO, name);
        let appearance = game.latest_appearance(card).unwrap();
        let _ = game
            .state
            .mint_appearance(appearance, HERO, ZoneType::Graveyard, false);
    }
    let records = game.policy_history.clone();
    let event_count = game.state.events.len();
    let first = game.state.permanents.len();
    game.refresh_priority_actions(HERO);
    game.edit_game_state(&[
        token("token.spirit"),
        move_card(
            HERO,
            "Pacifism",
            Some(SourceZone::Graveyard),
            Some(observed_id(&game, host)),
        ),
        move_card(
            HERO,
            "Liliana, Dreadhorde General",
            Some(SourceZone::Graveyard),
            None,
        ),
        move_card(
            HERO,
            "Leaves from the Vine",
            Some(SourceZone::Graveyard),
            None,
        ),
        MoveToBattlefield {
            player: OPPONENT.0,
            name: "Gray Ogre".into(),
            zone: Some(SourceZone::Library),
            controller: None,
            ready: false,
            tapped: true,
            attached_to: None,
        },
    ])
    .unwrap();
    assert_eq!(game.state.events.len(), event_count);
    assert_eq!(game.policy_history, records);
    assert!(game.state.pending_triggers.is_empty());
    assert!(!game.eligible_attackers(OPPONENT).contains(&host));
    let [spirit, aura, walker, saga, ogre] = [0, 1, 2, 3, 4].map(|i| PermanentId(first + i));
    let permanents = &game.state.permanents;
    let mut previous = permanents[watcher].as_ref().unwrap().timestamp.0;
    for id in [spirit, aura, walker, saga, ogre] {
        let row = permanents[id].as_ref().unwrap();
        assert!(row.timestamp.0 > previous);
        previous = row.timestamp.0;
    }
    let turn = game.state.turn.turn_number;
    let spirit = permanents[spirit].as_ref().unwrap();
    assert!(!spirit.without_continuous_control && !spirit.entered_this_turn(turn));
    let ogre = permanents[ogre].as_ref().unwrap();
    assert!(ogre.tapped && ogre.without_continuous_control && ogre.entered_this_turn(turn));
    assert_eq!(
        permanents[walker]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Loyalty),
        6
    );
    assert_eq!(
        permanents[saga]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Lore),
        1
    );
    game.perform_state_based_actions();
    assert_eq!(game.attached_permanent(aura), Some(host));
    assert!(game.permanent_object(walker).is_some());
}

#[test]
fn quiet_entry_preserves_hand_and_library_knowledge_and_retires_history_links() {
    let mut game = game();
    let pinned = put_on_board(&mut game, HERO, "Gray Ogre");
    let pinned_card = game
        .state
        .card_of(game.permanent_object(pinned).unwrap())
        .unwrap();
    game.edit_game_state(&[MovePermanent {
        permanent: observed_id(&game, pinned),
        to: LibraryBottom,
    }])
    .unwrap();
    let graveyard = game.move_object(
        outside_battlefield(&game, HERO, "Impact Tremors"),
        ZoneType::Graveyard,
    );
    let exile = game.move_object(
        outside_battlefield(&game, HERO, "Gleaming Barrier"),
        ZoneType::Exile,
    );
    let top = game.reveal_library_top(HERO).unwrap();
    let hand = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, HERO)
        .iter()
        .copied()
        .find(|&object| !game.state[object].types.is_instant_or_sorcery())
        .unwrap();
    let known = game.state[hand].definition_id;
    let hand_name = game.state[hand].name.clone();
    game.set_known_hand_count(HERO, known, 1);
    game.process_game_events();
    let graveyard = game.state[graveyard].id.0 as i32;
    let exile = game.state[exile].id.0 as i32;
    let before = game.policy_history.clone();
    game.refresh_priority_actions(HERO);
    let library_size = game.state.zones.size(ZoneType::Library, HERO);
    let ogre = move_card(HERO, "Gray Ogre", None, None);
    let hand_size = game.state.zones.size(ZoneType::Hand, HERO);
    game.edit_game_state(&[
        ogre.clone(),
        ogre,
        move_card(HERO, &hand_name, Some(SourceZone::Hand), None),
        move_card(HERO, "Impact Tremors", Some(SourceZone::Graveyard), None),
        move_card(HERO, "Gleaming Barrier", Some(SourceZone::Exile), None),
    ])
    .unwrap();
    let library = game.state.zones.zone_objects(ZoneType::Library, HERO);
    assert_eq!(library.len(), library_size - 2);
    assert_eq!(game.state.zones.size(ZoneType::Hand, HERO), hand_size - 1);
    let pinned = game.state.object_of(pinned_card);
    assert_eq!(library[0], pinned);
    assert!(game.state.library_order_pins[HERO.0].contains(&pinned));
    assert_eq!(library.iter().last(), Some(&top));
    assert_eq!(
        game.state.players[HERO.0].known_library.public[&0],
        game.state[top].definition_id
    );
    assert!(!game.state.players[HERO.0].known_hand.contains_key(&known));
    let mut expired = 0;
    for (before, after) in before.iter().zip(game.policy_history.iter()) {
        let mut expected = before.clone();
        if let HistoryReference::Card { context_id, .. } = &mut expected.source {
            if *context_id == Some(graveyard) || *context_id == Some(exile) {
                expired += 1;
                *context_id = None;
            }
        }
        assert_eq!(&expected, after);
    }
    assert_eq!(game.policy_history.len(), before.len());
    assert!(expired > 0);
}

#[test]
fn quiet_entry_refuses_invalid_batches_without_publishing_changes() {
    let mut game = game();
    let host = put_on_board(&mut game, HERO, "Gray Ogre");
    let land = put_on_board(&mut game, HERO, "Mountain");
    for name in ["Pacifism", "Lightning Bolt"] {
        let card = outside_battlefield(&game, HERO, name);
        game.move_object(card, ZoneType::Graveyard);
    }
    game.refresh_priority_actions(HERO);
    enable_exposure_and_statistics(&mut game);
    let pacifism = |host| move_card(HERO, "Pacifism", Some(SourceZone::Graveyard), host);
    let host_id = observed_id(&game, host);
    let before = game.state.deterministic_hash();
    let mut probe = game.clone();
    probe.edit_game_state(&[token("token.spirit")]).unwrap();
    let added = observed_id(&probe, PermanentId(game.state.permanents.len()));
    for invalid in [
        vec![SetTapped {
            permanent: added,
            tapped: true,
        }],
        vec![token("Spirit")],
        vec![token("lea.lightning_bolt")],
        vec![move_card(
            HERO,
            "Lightning Bolt",
            Some(SourceZone::Graveyard),
            None,
        )],
        vec![move_card(
            HERO,
            "Gray Ogre",
            Some(SourceZone::Graveyard),
            None,
        )],
        vec![pacifism(None)],
        vec![pacifism(Some(-1))],
        vec![
            pacifism(Some(host_id)),
            MovePermanent {
                permanent: host_id,
                to: Graveyard,
            },
        ],
    ] {
        let mut edits = vec![token("token.spirit")];
        edits.extend(invalid);
        assert!(game.edit_game_state(&edits).is_err(), "{edits:?}");
        assert_eq!(game.state.deterministic_hash(), before);
        assert!(game.card_capture.as_ref().unwrap().moves.is_empty());
    }
    let attached = pacifism(Some(host_id));
    let error = game
        .edit_game_state(&[attached.clone(), attached])
        .unwrap_err();
    assert_eq!(
        error.0,
        "game state edits: no \"Pacifism\" in player 0's graveyard"
    );
    assert_eq!(game.state.deterministic_hash(), before);
    assert!(game.card_capture.as_ref().unwrap().moves.is_empty());

    let illegal_aura = pacifism(Some(observed_id(&game, land)));
    let error = game.edit_game_state(&[illegal_aura]).unwrap_err();
    assert!(error
        .0
        .contains("added Aura \"Pacifism\" has an illegal attachment"));
    assert_eq!(game.state.deterministic_hash(), before);
}

fn enable_exposure_and_statistics(game: &mut Game) {
    let initial = snapshots(game);
    game.statistics = Some(Box::new(Statistics::new(&initial, true)));
    game.card_capture = Some(Box::new(CardCapture::new(
        game,
        initial,
        CaptureMode::Exposure,
    )));
}

#[test]
fn automatic_source_uses_all_six_tiers_and_preserves_the_known_hand_minimum() {
    let mut game = game();
    let land = put_on_board(&mut game, HERO, "Mountain");
    let source = game.permanent_object(land).unwrap();
    let ability_set = AbilitySet::Printed(game.state[source].definition_id);
    let name = "Gray Ogre";
    let [library, first_hand, second_hand, linked, granted, countered, plain, graveyard] =
        <[_; 8]>::try_from(
            [ZoneType::Library, ZoneType::Hand]
                .into_iter()
                .flat_map(|zone| game.state.zones.zone_objects(zone, HERO).iter().copied())
                .filter(|&object| game.state[object].name == name)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let place = |game: &mut Game, object, zone| {
        let appearance = game.latest_appearance(object).unwrap();
        game.state
            .mint_appearance(appearance, HERO, zone, false)
            .arrival
            .into_id()
    };
    let library = place(&mut game, library, ZoneType::Library);
    let unknown = place(&mut game, first_hand, ZoneType::Hand);
    let known = place(&mut game, second_hand, ZoneType::Hand);
    let linked = place(&mut game, linked, ZoneType::Exile);
    let granted = place(&mut game, granted, ZoneType::Hand);
    let granted_card = game.state.card_of(granted).unwrap();
    game.complete_foretell(HERO, granted_card);
    let granted = game.state.object_of(granted_card);
    let mut entry = ZoneEntry::default();
    entry.counters.change(CounterKind::Stash, 1);
    let countered = game
        .move_object_with_entry(
            game.latest_appearance(countered).unwrap(),
            ZoneType::Exile,
            entry,
        )
        .unwrap()
        .arrival
        .into_id();
    let plain = place(&mut game, plain, ZoneType::Exile);
    let graveyard = place(&mut game, graveyard, ZoneType::Graveyard);
    game.process_game_events();
    game.state.exile_links.push(ExileLink {
        source,
        ability_set,
        exiled_object: linked,
        turn: 0,
        return_to: Some(crate::state::zone::ZoneType::Battlefield),
    });

    let definition = game.state[known].definition_id;
    game.set_known_hand_count(HERO, definition, 1);
    game.refresh_priority_actions(HERO);
    enable_exposure_and_statistics(&mut game);
    let move_ogre = move_card(HERO, name, None, None);

    let mut branch = game.rollback_snapshot();
    branch
        .edit_game_state(&[move_ogre.clone(), move_ogre.clone()])
        .unwrap();
    assert_eq!(branch.state.players[HERO.0].known_hand[&definition], 1);

    let expected = [
        library, unknown, plain, graveyard, known, linked, granted, countered,
    ];
    game.edit_game_state(&vec![move_ogre; expected.len()])
        .unwrap();
    assert!(!game.state.players[HERO.0]
        .known_hand
        .contains_key(&definition));
    assert!(game.state.exile_links.is_empty());
    let capture = game.card_capture.as_ref().unwrap();
    let (entries, refills) = capture.moves.split_at(expected.len());
    for (entry, object) in entries.iter().zip(expected) {
        assert_eq!(entry.object.copy, object.slot());
        assert_eq!(entry.object.zone, Some(ZoneType::Battlefield));
    }
    assert_eq!(refills.len(), 2);
    for refill in refills {
        assert_eq!(refill.from, Some(ZoneType::Library));
        assert_eq!(refill.object.zone, Some(ZoneType::Hand));
    }
}

#[test]
fn automatic_source_replaces_a_hand_card_quietly_without_using_marked_library_cards() {
    let mut game = game();
    let mut card = outside_battlefield(&game, HERO, "Pacifism");
    if game.state.zones.zone_of(card) == Some(ZoneType::Library) {
        let appearance = game.latest_appearance(card).unwrap();
        card = game
            .state
            .mint_appearance(appearance, HERO, ZoneType::Hand, false)
            .arrival
            .into_id();
    }
    let host = put_on_board(&mut game, OPPONENT, "Gray Ogre");
    game.process_game_events();
    let definition = game.state[card].definition_id;
    game.set_known_hand_count(HERO, definition, 1);
    let pinned = game.library_from_top(HERO).last().unwrap();
    game.state.library_order_pins_mut(HERO).insert(pinned);
    let top = game.reveal_library_top(HERO).unwrap();
    game.process_game_events();
    game.refresh_priority_actions(HERO);
    enable_exposure_and_statistics(&mut game);

    let known_library = game.state.players[HERO.0].known_library.clone();
    let hand_size = game.state.zones.size(ZoneType::Hand, HERO);
    let library = game
        .state
        .zones
        .zone_objects(ZoneType::Library, HERO)
        .to_vec();
    let events = game.state.events.len();
    let draws = game.state.turn.history[HERO.0].cards_drawn;
    let host = observed_id(&game, host);
    let edit = move_card(HERO, "Pacifism", None, Some(host));
    let before = game.state.deterministic_hash();

    let error = game
        .edit_game_state(&[edit.clone(), edit.clone()])
        .unwrap_err();
    assert_eq!(
        error.0,
        "game state edits: no \"Pacifism\" in player 0's library, hand, exile, or graveyard"
    );
    assert_eq!(game.state.deterministic_hash(), before);
    assert!(game.card_capture.as_ref().unwrap().moves.is_empty());

    let mut replacements = BTreeSet::new();
    for seed in 0..8 {
        let mut branch = game.rollback_snapshot();
        branch.reseed(seed);
        branch.edit_game_state(std::slice::from_ref(&edit)).unwrap();
        assert_eq!(branch.state.zones.size(ZoneType::Hand, HERO), hand_size);
        assert_eq!(
            branch.state.zones.size(ZoneType::Library, HERO),
            library.len() - 1
        );
        assert_eq!(branch.state.players[HERO.0].known_library, known_library);
        assert_eq!(branch.library_from_top(HERO).next(), Some(top));
        assert_eq!(branch.library_from_top(HERO).last(), Some(pinned));
        assert!(branch.state.library_order_pins[HERO.0].contains(&pinned));
        assert!(!branch.state.players[HERO.0]
            .known_hand
            .contains_key(&definition));
        assert_eq!(branch.state.turn.history[HERO.0].cards_drawn, draws);
        assert_eq!(branch.state.events.len(), events);
        let capture = branch.card_capture.as_ref().unwrap();
        let [entry, replacement] = capture.moves.as_slice() else {
            panic!("expected the battlefield entry and hand replacement");
        };
        assert_eq!(entry.from, Some(ZoneType::Hand));
        assert_eq!(entry.object.zone, Some(ZoneType::Battlefield));
        assert_eq!(replacement.from, Some(ZoneType::Library));
        assert_eq!(replacement.object.zone, Some(ZoneType::Hand));
        assert_eq!(replacement.cause, "selection");
        assert!(library
            .iter()
            .any(|object| object.slot() == replacement.object.copy));
        replacements.insert(replacement.object.copy);
        let retained = reduce_capture(&serde_json::to_string(capture).unwrap()).unwrap();
        let live = branch.statistics.as_ref().unwrap().rows();
        assert_eq!(
            serde_json::to_value(live).unwrap(),
            serde_json::to_value(retained).unwrap()
        );
    }
    assert!(replacements.len() > 1);
}

fn empty_library_into_hand(game: &mut Game) {
    for object in game.library_from_top(HERO).collect::<Vec<_>>() {
        let appearance = game.latest_appearance(object).unwrap();
        let _ = game
            .state
            .mint_appearance(appearance, HERO, ZoneType::Hand, false);
    }
}

#[test]
fn hand_refill_leaves_the_last_library_card_available_to_later_edits() {
    let mut game = game();
    empty_library_into_hand(&mut game);
    let library_card = outside_battlefield(&game, HERO, "Liliana, Dreadhorde General");
    let appearance = game.latest_appearance(library_card).unwrap();
    let top = game
        .state
        .mint_appearance(appearance, HERO, ZoneType::Library, false)
        .arrival
        .into_id();
    game.reveal_library_top(HERO);
    game.process_game_events();
    game.refresh_priority_actions(HERO);
    let hand_size = game.state.zones.size(ZoneType::Hand, HERO);
    let take_hand = move_card(HERO, "Gleaming Barrier", None, None);

    // With no second edit, even the publicly known last card refills the hand.
    let mut refilled = game.rollback_snapshot();
    refilled
        .edit_game_state(std::slice::from_ref(&take_hand))
        .unwrap();
    let definition = game.state[top].definition_id;
    assert_eq!(
        refilled.state.players[HERO.0].known_hand.get(&definition),
        Some(&1)
    );
    assert_eq!(refilled.state.zones.size(ZoneType::Hand, HERO), hand_size);

    let mut explicit = game.rollback_snapshot();
    explicit
        .edit_game_state(&[
            move_card(HERO, "Gleaming Barrier", Some(SourceZone::Hand), None),
            move_card(
                HERO,
                "Liliana, Dreadhorde General",
                Some(SourceZone::Library),
                None,
            ),
        ])
        .unwrap();
    for zone in [None, Some(SourceZone::Library)] {
        let mut branch = game.rollback_snapshot();
        let take_library = move_card(HERO, "Liliana, Dreadhorde General", zone, None);
        branch
            .edit_game_state(&[take_hand.clone(), take_library])
            .unwrap();
        assert_eq!(branch.state.zones.size(ZoneType::Hand, HERO), hand_size - 1);
        assert_eq!(branch.state.zones.size(ZoneType::Library, HERO), 0);
        assert_eq!(branch.state.zones.size(ZoneType::Battlefield, HERO), 2);
        assert_eq!(
            branch.state.deterministic_hash(),
            explicit.state.deterministic_hash()
        );
    }
}

#[test]
fn automatic_source_still_moves_the_card_with_an_empty_library() {
    let mut game = game();
    let land = put_on_board(&mut game, HERO, "Mountain");
    empty_library_into_hand(&mut game);
    game.refresh_priority_actions(HERO);
    let hand_size = game.state.zones.size(ZoneType::Hand, HERO);
    let edit = move_card(HERO, "Gray Ogre", None, None);
    let bottom = MovePermanent {
        permanent: observed_id(&game, land),
        to: LibraryBottom,
    };
    for edits in [
        vec![edit.clone()],
        vec![edit.clone(), bottom.clone()],
        vec![bottom, edit],
    ] {
        let mut branch = game.rollback_snapshot();
        branch.edit_game_state(&edits).unwrap();
        let bottomed = edits.len() - 1;
        assert_eq!(branch.state.zones.size(ZoneType::Hand, HERO), hand_size - 1);
        assert_eq!(branch.state.zones.size(ZoneType::Library, HERO), bottomed);
        assert_eq!(
            branch.state.zones.size(ZoneType::Battlefield, HERO),
            2 - bottomed
        );
        let top = branch.library_from_top(HERO).next();
        if let Some(card) = top {
            assert_eq!(branch.state[card].name, "Mountain");
            assert!(branch.state.library_order_pins[HERO.0].contains(&card));
        }
    }
}

#[test]
fn quiet_removal_keeps_a_token_copys_mana_value() {
    let mut game = game();
    let ogre = put_on_board(&mut game, HERO, "Gray Ogre");
    let values = game.copiable_values(game.permanent_object(ogre).unwrap());
    let spirit = game.create_token("token.spirit", HERO).unwrap();
    let object = game.permanent_object(spirit).unwrap();
    game.apply_continuous(
        None,
        HERO,
        [Affected::Object(object)],
        Modification::Copy(values.into()),
        EffectDuration::EndOfTurn,
    );
    assert_eq!(game.object_mana_value(object), 3);
    game.edit_game_state(&[MovePermanent {
        permanent: observed_id(&game, spirit),
        to: Exile,
    }])
    .unwrap();
    assert!(game.state.object(object).is_err());
    assert!(game.state.effects.copy_on(object).is_none());
    assert_eq!(game.object_mana_value(object), 3);
}

#[test]
fn quiet_token_records_its_later_sacrifice_resolution() {
    use crate::state::mana::Mana;

    let mut game = game();
    enable_exposure_and_statistics(&mut game);
    game.edit_game_state(&[token("token.clue"), token("token.spirit")])
        .unwrap();
    let (clue, spirit) = {
        let mut tokens = game.iter_battlefield_permanents(HERO);
        (tokens.next().unwrap(), tokens.next().unwrap())
    };
    let spirit_object = game.permanent_object(spirit).unwrap();
    let removal = MovePermanent {
        permanent: observed_id(&game, spirit),
        to: Exile,
    };
    game.edit_game_state(&[removal]).unwrap();
    let capture = game.card_capture.as_ref().unwrap();
    let [clue_entry, spirit_entry, spirit_exit] = capture.moves.as_slice() else {
        panic!("expected two token entries and one exit");
    };
    for movement in [clue_entry, spirit_entry] {
        assert_eq!(movement.from, None);
        assert_eq!(movement.object.zone, Some(ZoneType::Battlefield));
    }
    assert_eq!(spirit_exit.object.copy, spirit_object.slot());
    assert_eq!(spirit_exit.from, Some(ZoneType::Battlefield));
    assert_eq!(spirit_exit.object.zone, None);
    for _ in 0..2 {
        game.state.mana_pool_mut(HERO).add(&Mana::parse("C"), None);
    }
    game.activate_ability_action(HERO, clue, 0).unwrap();
    game.resolve_top_of_stack();
    let rows = game.statistics.as_ref().unwrap().rows();
    let row = rows.iter().find(|row| row.name == "Clue Token").unwrap();
    assert_eq!(row.resolutions, Some(1));
    let retained =
        reduce_capture(&serde_json::to_string(game.card_capture.as_ref().unwrap()).unwrap())
            .unwrap();
    assert_eq!(
        serde_json::to_value(rows).unwrap(),
        serde_json::to_value(retained).unwrap()
    );
}

#[test]
fn quiet_graveyard_move_keeps_a_full_history_without_firing_death_triggers() {
    let mut game = game();
    for _ in 0..HISTORY_LIMIT {
        put_on_board(&mut game, HERO, "Mountain");
    }
    let barrier = put_on_board(&mut game, HERO, "Gleaming Barrier");
    game.process_game_events();
    let permanent = observed_id(&game, barrier);
    let object = game.permanent_object(barrier).unwrap();
    let card = game.state.card_of(object).unwrap();
    let context = game.observed_object_id(object).0 as i32;
    let history = game.policy_history.clone();
    assert_eq!(history.len(), HISTORY_LIMIT);
    let HistoryReference::Card {
        context_id, zone, ..
    } = history.back().unwrap().source
    else {
        panic!("expected battlefield arrival");
    };
    assert_eq!(
        (context_id, zone),
        (Some(context), Some(ZoneType::Battlefield))
    );
    let events = game.state.events.len();

    game.edit_game_state(&[MovePermanent {
        permanent,
        to: Graveyard,
    }])
    .unwrap();

    let arrival = game.state.object_of(card);
    assert_ne!(arrival, object);
    assert!(game.state.live(object).is_none());
    assert!(game.permanent_object(barrier).is_none());
    assert!(game
        .state
        .zones
        .contains(arrival, ZoneType::Graveyard, HERO));
    assert_eq!(game.state.events.len(), events);
    assert_eq!(game.state.turn.history[HERO.0].creatures_died, 0);
    assert!(game.state.pending_triggers.is_empty());
    assert!(game.state.stack_objects.is_empty());
    assert_eq!(game.policy_history.len(), HISTORY_LIMIT);
    let last = HISTORY_LIMIT - 1;
    for index in 0..last {
        assert_eq!(game.policy_history[index], history[index]);
    }
    let mut expected = history[last].clone();
    if let HistoryReference::Card { context_id, .. } = &mut expected.source {
        *context_id = None;
    }
    assert_eq!(game.policy_history[last], expected);
}

#[test]
fn quiet_move_preserves_exile_cards_and_defers_an_unattached_aura() {
    let mut game = game();
    let source = put_on_board(&mut game, HERO, "Gleaming Barrier");
    let host = game.permanent_object(source).unwrap();
    // An Aura entering without being cast chooses its object (CR 303.4f), so
    // this fixture places it quietly and attaches it by hand.
    let aura = game
        .scenario_force_battlefield(OPPONENT, "Pacifism", true)
        .unwrap();
    let aura_card = game
        .state
        .card_of(game.permanent_object(aura).unwrap())
        .unwrap();
    game.state.permanents[aura].as_mut().unwrap().attached_to =
        Some(crate::state::game_object::AttachmentTarget::Permanent(host));
    let ogre = put_on_board(&mut game, OPPONENT, "Gray Ogre");
    let exiled = game.move_object(game.permanent_object(ogre).unwrap(), ZoneType::Exile);
    let ability_set = AbilitySet::Printed(game.state[host].definition_id);
    game.state.exile_links.push(ExileLink {
        source: host,
        ability_set,
        exiled_object: exiled,
        turn: 0,
        return_to: Some(crate::state::zone::ZoneType::Battlefield),
    });

    game.edit_game_state(&[MovePermanent {
        permanent: observed_id(&game, source),
        to: Exile,
    }])
    .unwrap();

    assert!(game.state.exile_links.is_empty());
    assert!(game.state.zones.contains(exiled, ZoneType::Exile, OPPONENT));
    assert!(game.permanent_object(aura).is_some());
    game.perform_state_based_actions();
    let aura_arrival = game.state.object_of(aura_card);
    assert!(game
        .state
        .zones
        .contains(aura_arrival, ZoneType::Graveyard, OPPONENT));
}

#[test]
fn quiet_exile_departure_prefers_unlinked_cards_and_clears_consumed_links() {
    let mut game = game();
    let light = put_on_board(&mut game, HERO, "Banishing Light");
    let source = game.permanent_object(light).unwrap();
    let ogre = put_on_board(&mut game, OPPONENT, "Gray Ogre");
    let exiled = game.move_object(game.permanent_object(ogre).unwrap(), ZoneType::Exile);
    let link = ExileLink {
        source,
        ability_set: AbilitySet::Printed(game.state[source].definition_id),
        exiled_object: exiled,
        turn: 0,
        return_to: Some(crate::state::zone::ZoneType::Battlefield),
    };
    game.state.exile_links.push(link.clone());
    let unlinked = game.move_object(
        outside_battlefield(&game, OPPONENT, "Gray Ogre"),
        ZoneType::Exile,
    );
    let has_link = |game: &Game| {
        Observation::for_player(game, HERO)
            .agent_permanents
            .iter()
            .find(|permanent| permanent.id == observed_id(game, light))
            .unwrap()
            .has_exile_link
    };

    assert!(has_link(&game));
    let edit = move_card(OPPONENT, "Gray Ogre", Some(SourceZone::Exile), None);
    game.edit_game_state(std::slice::from_ref(&edit)).unwrap();
    assert_eq!(
        game.state
            .zones
            .successor(unlinked)
            .and_then(|object| game.state.zones.zone_of(object)),
        Some(ZoneType::Battlefield)
    );
    assert!(game.state.zones.contains(exiled, ZoneType::Exile, OPPONENT));
    assert!(has_link(&game));

    game.edit_game_state(&[edit]).unwrap();
    assert!(game.state.exile_links.is_empty());
    assert!(!has_link(&game));

    // The projection also ignores a stale link pending normal pruning.
    game.state.exile_links.push(link);
    assert!(!has_link(&game));
}

#[test]
fn quiet_exile_departure_prefers_a_copy_without_grants_or_counters() {
    let mut game = game();
    let name = "Gray Ogre";
    let first = outside_battlefield(&game, HERO, name);
    let in_hand = game.move_object(first, ZoneType::Hand);
    let card = game.state.card_of(in_hand).unwrap();
    game.complete_foretell(HERO, card);
    let foretold = game.state.object_of(card);
    assert!(game.is_face_down_in_exile(foretold));

    let mut entry = ZoneEntry::default();
    entry.counters.change(CounterKind::Stash, 1);
    let stashed = game
        .move_object_with_entry(
            game.latest_appearance(outside_battlefield(&game, HERO, name))
                .unwrap(),
            ZoneType::Exile,
            entry,
        )
        .unwrap()
        .arrival
        .into_id();
    let plain = game.move_object(outside_battlefield(&game, HERO, name), ZoneType::Exile);
    assert_eq!(
        game.state
            .zones
            .zone_objects(ZoneType::Exile, HERO)
            .to_vec(),
        [foretold, stashed, plain]
    );
    game.refresh_priority_actions(HERO);

    game.edit_game_state(&[move_card(HERO, name, Some(SourceZone::Exile), None)])
        .unwrap();

    assert!(game.is_foretold(foretold));
    assert!(game.is_face_down_in_exile(foretold));
    assert!(game.state.zones.contains(stashed, ZoneType::Exile, HERO));
    assert_eq!(
        game.state.object_counters[&stashed].get(CounterKind::Stash),
        1
    );
    let arrival = game.state.zones.successor(plain).unwrap();
    assert!(game
        .state
        .zones
        .contains(arrival, ZoneType::Battlefield, HERO));
}

#[test]
fn quiet_exile_departure_ignores_a_grant_whose_source_left() {
    let mut game = game();
    let name = "Gray Ogre";
    let source = put_on_board(&mut game, HERO, "Mountain");
    let exiled = game.move_object(outside_battlefield(&game, HERO, name), ZoneType::Exile);
    let plain = game.move_object(outside_battlefield(&game, HERO, name), ZoneType::Exile);
    let source_object = game.permanent_object(source);
    game.state.cast_permissions.grants.push(PlayGrant {
        source: source_object,
        ..PlayGrant::new(
            exiled,
            HERO,
            PlayDuration::WhileControllingSource,
            PlayTerms::default(),
        )
    });
    let source = observed_id(&game, source);
    game.refresh_priority_actions(HERO);

    game.edit_game_state(&[
        MovePermanent {
            permanent: source,
            to: Graveyard,
        },
        move_card(HERO, name, Some(SourceZone::Exile), None),
    ])
    .unwrap();

    let arrival = game.state.zones.successor(exiled).unwrap();
    assert!(game
        .state
        .zones
        .contains(arrival, ZoneType::Battlefield, HERO));
    assert!(game.state.zones.contains(plain, ZoneType::Exile, HERO));
}

#[test]
fn quiet_exile_departure_skips_a_card_a_waiting_trigger_will_return() {
    let mut game = game();
    let name = "Gray Ogre";
    let ogre = put_on_board(&mut game, HERO, name);
    let flickered = game.move_object(game.permanent_object(ogre).unwrap(), ZoneType::Exile);
    let source = game.state.zones.zone_objects(ZoneType::Library, HERO)[0];
    // Kykar's mode: "exile ... return it at the beginning of the next end step".
    game.state.delayed_triggers.push(DelayedTrigger {
        departed: None,
        remembered: vec![ObjectBinding {
            object: flickered,
            selection: None,
            known_to: [true, true],
        }],
        event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::End,
            Actor::AnyPlayer,
        ))),
        controller: HERO,
        source_identity: AbilitySource::exact(source),
        effects: DelayedEffects::new(Vec::new()),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::Never,
        x: 0,
    });
    let plain = game.move_object(outside_battlefield(&game, HERO, name), ZoneType::Exile);
    game.refresh_priority_actions(HERO);
    let edit = move_card(HERO, name, Some(SourceZone::Exile), None);

    game.edit_game_state(std::slice::from_ref(&edit)).unwrap();
    assert!(game.state.zones.contains(flickered, ZoneType::Exile, HERO));
    let arrival = game.state.zones.successor(plain).unwrap();
    assert!(game
        .state
        .zones
        .contains(arrival, ZoneType::Battlefield, HERO));

    // With no other exiled copy, the remembered card is still the fallback.
    game.edit_game_state(&[edit]).unwrap();
    assert_eq!(
        game.state
            .zones
            .successor(flickered)
            .and_then(|object| game.state.zones.zone_of(object)),
        Some(ZoneType::Battlefield)
    );
}

#[test]
fn quiet_move_retires_combatants_and_defenders() {
    let mut game = game();
    let walker = put_on_board(&mut game, OPPONENT, "Liliana, Dreadhorde General");
    let defender = game.permanent_object(walker).unwrap();
    game.state.combat = Some(Box::<CombatState>::default());
    let attacking = |game: &mut Game, target| {
        game.create_token_attacking("token.soldier", HERO, target)
            .unwrap()
    };
    let unblocked = attacking(&mut game, AttackTarget::Permanent(defender));
    let blocked = attacking(&mut game, AttackTarget::Player(OPPONENT));
    let removed = attacking(&mut game, AttackTarget::Player(OPPONENT));
    let blocker = game.create_token("token.soldier", OPPONENT).unwrap();
    let removed_object = game.permanent_object(removed).unwrap();
    let blocker_object = game.permanent_object(blocker).unwrap();
    game.declare_blocker(blocker, Some(blocked)).unwrap();
    let life = game.state.players[OPPONENT.0].life;

    game.edit_game_state(&[walker, removed, blocker].map(|id| MovePermanent {
        permanent: observed_id(&game, id),
        to: LibraryBottom,
    }))
    .unwrap();

    let combat = game.state.combat.as_ref().unwrap();
    assert_eq!(combat.attackers().collect::<Vec<_>>(), [unblocked, blocked]);
    assert_eq!(combat.defender(unblocked), None);
    assert!(combat.is_blocked(blocked));
    assert!(combat.attacker_to_blockers[&blocked].is_empty());
    assert!(game.state.live(removed_object).is_none());
    assert!(game.state.live(blocker_object).is_none());
    game.resolve_combat_damage();
    assert_eq!(game.state.players[OPPONENT.0].life, life);
}

#[test]
fn library_bottom_keeps_existing_knowledge_and_pins_the_card() {
    let mut game = game();
    let ogre = put_on_board(&mut game, OPPONENT, "Gray Ogre");
    let top = game.reveal_library_top(OPPONENT).unwrap();
    let card = game
        .state
        .card_of(game.permanent_object(ogre).unwrap())
        .unwrap();

    game.edit_game_state(&[MovePermanent {
        permanent: observed_id(&game, ogre),
        to: LibraryBottom,
    }])
    .unwrap();
    game.shuffle_unseen_libraries(19);

    let library = game.state.zones.zone_objects(ZoneType::Library, OPPONENT);
    let arrival = game.state.object_of(card);
    assert_eq!(library.iter().next(), Some(&arrival));
    assert_eq!(library.iter().last(), Some(&top));
    let facts = &game.state.players[OPPONENT.0].known_library.public;
    assert_eq!(facts.get(&0), Some(&game.state[top].definition_id));
    assert_eq!(
        facts.get(&(library.len() - 1)),
        Some(&game.state[arrival].definition_id)
    );
    game.assert_library_knowledge();
}

#[test]
fn bottoming_a_melded_permanent_places_both_physical_cards() {
    let mut game = game();
    let first = put_on_board(&mut game, HERO, "Gray Ogre");
    let object = game.permanent_object(first).unwrap();
    let primary = game.state.card_of(object).unwrap();
    let partner = game.state.zones.top(ZoneType::Library, HERO).unwrap();
    let second = game.state.card_of(partner).unwrap();
    game.move_object(partner, ZoneType::Exile);
    game.state.zones.join_melded_card(object, second);
    enable_exposure_and_statistics(&mut game);

    game.edit_game_state(&[MovePermanent {
        permanent: observed_id(&game, first),
        to: LibraryBottom,
    }])
    .unwrap();

    let library = game.state.zones.zone_objects(ZoneType::Library, HERO);
    assert_eq!(game.state.card_of(library[0]), Some(second));
    assert_eq!(game.state.card_of(library[1]), Some(primary));
    assert!(game.state.zones.melded_card(object).is_none());
    let capture = game.card_capture.as_ref().unwrap();
    let [first_move, second_move] = capture.moves.as_slice() else {
        panic!("expected both physical cards to move");
    };
    for (movement, object) in [(first_move, object), (second_move, partner)] {
        assert_eq!(movement.object.copy, object.slot());
        assert_eq!(movement.from, Some(ZoneType::Battlefield));
        assert_eq!(movement.object.zone, Some(ZoneType::Library));
        let original = capture
            .initial
            .iter()
            .find(|snapshot| snapshot.copy == movement.object.copy)
            .unwrap();
        assert_eq!(original.zone, movement.from);
        assert_eq!(movement.object.incarnation, original.incarnation + 1);
    }
}

#[test]
fn scalar_edits_preserve_turn_facts_and_validate_the_entire_batch() {
    let mut game = game();
    let ogre = put_on_board(&mut game, HERO, "Gray Ogre");
    let object = game.permanent_object(ogre).unwrap();
    let permanent = observed_id(&game, ogre);
    game.state.tap(ogre);
    game.state.change_counters(ogre, CounterKind::Stun, 1);
    game.state.mark_damage(ogre, 1, true);
    game.state.mark_dealt_damage(ogre);
    let history = game.policy_history.clone();
    let before = game.state.deterministic_hash();
    let life = SetLife {
        player: HERO.0,
        life: 5,
    };
    let remove = MovePermanent {
        permanent,
        to: Graveyard,
    };
    let damage = SetDamage {
        permanent,
        damage: 0,
    };

    for edits in [
        vec![life.clone(), remove.clone(), damage.clone()],
        vec![life.clone(), remove.clone(), remove.clone()],
        vec![
            life.clone(),
            SetDamage {
                permanent,
                damage: -1,
            },
        ],
        vec![
            life.clone(),
            SetTapped {
                permanent: -1,
                tapped: true,
            },
        ],
        vec![life.clone(), SetLife { player: 2, life: 5 }],
    ] {
        assert!(game.edit_game_state(&edits).is_err());
        assert_eq!(game.state.deterministic_hash(), before);
    }

    game.edit_game_state(&[
        life,
        damage,
        SetTapped {
            permanent,
            tapped: false,
        },
        SetCounters {
            permanent,
            counter: CounterKind::Trample,
            count: 1,
        },
        SetCounters {
            permanent,
            counter: CounterKind::PlusOnePlusOne,
            count: i32::MAX,
        },
    ])
    .unwrap();

    let row = game.state.permanents[ogre].as_ref().unwrap();
    assert_eq!(row.object, object);
    assert_eq!(row.counter_count(CounterKind::Stun), 1);
    assert_eq!(row.damage, 0);
    assert!(!row.tapped);
    assert!(!row.deathtouch_damage);
    assert!(row.history.taken_this_turn());
    assert!(row
        .keyword_counter_timestamps
        .contains_key(&CounterKind::Trample));
    assert_eq!(game.characteristics(ogre).power, i32::MAX);
    assert_eq!(game.state.players[HERO.0].life, 5);
    assert_eq!(game.state.turn.history[HERO.0].life_lost, 0);
    assert_eq!(game.policy_history, history);

    game.phase_out([game.lookup_current_permanent(object).unwrap()]);
    assert!(game
        .edit_game_state(&[remove])
        .unwrap_err()
        .0
        .contains("phased out"));
}

#[test]
fn clear_hand_and_move_card_preserve_library_and_hand_invariants() {
    let mut game = game();
    let total_cards = game.state.zones.size(ZoneType::Hand, HERO)
        + game.state.zones.size(ZoneType::Library, HERO);
    // Record a public top-of-library fact before clearing hand to bottom.
    let top = game.library_from_top(HERO).next().unwrap();
    let top_def = game.state[top].definition_id;
    game.state.known_library_mut(HERO).public.insert(0, top_def);

    game.edit_game_state(&[ClearHand { player: HERO.0 }])
        .unwrap();
    assert_eq!(game.state.zones.size(ZoneType::Hand, HERO), 0);
    assert_eq!(game.state.zones.size(ZoneType::Library, HERO), total_cards);
    assert!(game.state.players[HERO.0].known_hand.is_empty());
    assert_eq!(game.library_from_top(HERO).next().unwrap(), top);

    game.edit_game_state(&[
        MoveCard {
            player: HERO.0,
            name: "Lightning Bolt".into(),
            to: CardDestination::Hand,
            zone: Some(SourceZone::Library),
        },
        MoveCard {
            player: HERO.0,
            name: "Gray Ogre".into(),
            to: CardDestination::Graveyard,
            zone: Some(SourceZone::Library),
        },
        MoveCard {
            player: HERO.0,
            name: "Pacifism".into(),
            to: CardDestination::Exile,
            zone: Some(SourceZone::Library),
        },
        MoveCard {
            player: HERO.0,
            name: "Banishing Light".into(),
            to: CardDestination::LibraryBottom,
            zone: Some(SourceZone::Library),
        },
    ])
    .unwrap();

    let hand_names: Vec<_> = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, HERO)
        .iter()
        .map(|&id| game.state[id].name.as_str())
        .collect();
    assert_eq!(hand_names, ["Lightning Bolt"]);
    let gy_names: Vec<_> = game
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, HERO)
        .iter()
        .map(|&id| game.state[id].name.as_str())
        .collect();
    assert_eq!(gy_names, ["Gray Ogre"]);
    let exile_names: Vec<_> = game
        .state
        .zones
        .zone_objects(ZoneType::Exile, HERO)
        .iter()
        .map(|&id| game.state[id].name.as_str())
        .collect();
    assert_eq!(exile_names, ["Pacifism"]);
    let bottom = game.state.zones.zone_objects(ZoneType::Library, HERO)[0];
    assert_eq!(game.state[bottom].name, "Banishing Light");

    // Moving a card to the same non-library zone is rejected without mutating state.
    let before = game.state.deterministic_hash();
    assert!(game
        .edit_game_state(&[MoveCard {
            player: HERO.0,
            name: "Lightning Bolt".into(),
            to: CardDestination::Hand,
            zone: Some(SourceZone::Hand),
        }])
        .is_err());
    assert_eq!(game.state.deterministic_hash(), before);
}

#[test]
fn card_edits_move_a_known_library_card_to_hand_or_graveyard() {
    let mut game = game();
    let top = game.state.zones.top(ZoneType::Library, HERO).unwrap();
    let card = game.state.card_of(top).unwrap();
    let definition = game.state[top].definition_id;
    let name = game.state[top].name.clone();
    game.state
        .known_library_mut(HERO)
        .public
        .insert(0, definition);
    let mut to_hand = game.clone();
    let edit = |to| MoveCard {
        player: HERO.0,
        name: name.clone(),
        zone: Some(SourceZone::Library),
        to,
    };
    // Request the marked card by leaving only one copy of its name in the
    // library. The edit prefers unmarked copies when there is a choice.
    let matching = game
        .state
        .zones
        .zone_objects(ZoneType::Library, HERO)
        .iter()
        .filter(|&&object| game.state[object].definition_id == definition)
        .count();
    for _ in 1..matching {
        game.edit_game_state(&[edit(CardDestination::Graveyard)])
            .unwrap();
        to_hand
            .edit_game_state(&[edit(CardDestination::Graveyard)])
            .unwrap();
    }
    game.edit_game_state(&[edit(CardDestination::Graveyard)])
        .unwrap();
    to_hand
        .edit_game_state(&[edit(CardDestination::Hand)])
        .unwrap();
    assert_eq!(
        game.state.zones.zone_of(game.state.object_of(card)),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(
        to_hand.state.zones.zone_of(to_hand.state.object_of(card)),
        Some(ZoneType::Hand)
    );
    assert!(!game.state.players[HERO.0]
        .known_hand
        .contains_key(&definition));
    assert_eq!(to_hand.state.players[HERO.0].known_hand[&definition], 1);
}
