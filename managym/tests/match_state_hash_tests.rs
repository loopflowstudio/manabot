use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use managym::{
    cards::content_pack::{default_content_pack, ContentPack},
    flow::turn::RecordedCast,
    state::{
        ability::AbilityKey,
        card::{
            CardDefId, CardDefinition, Keyword, Keywords, PrintedCharacteristics, SpellProfile,
        },
        game_object::{PlayerId, PublicId, Timestamp},
        permanent::{CounterKind, Counters},
        predicate::GraveyardArrival,
        stack_object::{SpellOnStack, StackObject},
        zone::ZoneType,
    },
    Game, MATCH_STATE_HASH_VERSION,
};

#[test]
fn sparse_counters_preserve_ordered_serialization_across_spill_and_removal() {
    let mut counters = Counters::default();
    // Insert out of order and exceed the two inline entries. Canonical bytes
    // must match the previous dense representation, independently of storage.
    counters.change(CounterKind::Fire, 3);
    counters.change(CounterKind::Stun, 2);
    counters.change(CounterKind::PlusOnePlusOne, 1);
    assert_eq!(
        serde_json::to_string(&counters).unwrap(),
        r#"{"plus_one_plus_one":1,"stun":2,"fire":3}"#
    );
    let retained = counters.clone();
    counters.change(CounterKind::Stun, -9);
    assert_eq!(retained.get(CounterKind::Stun), 2);
    assert_eq!(
        serde_json::to_string(&counters).unwrap(),
        r#"{"plus_one_plus_one":1,"fire":3}"#
    );
    counters.change(CounterKind::Fire, i32::MAX);
    assert_eq!(counters.get(CounterKind::Fire), i32::MAX);
    counters.change(CounterKind::Fire, i32::MIN);
    counters.change(CounterKind::PlusOnePlusOne, -1);
    assert!(counters.is_empty());
    assert_eq!(serde_json::to_string(&counters).unwrap(), "{}");
}

#[test]
fn keyword_serialization_contains_only_present_kinds_in_enum_order() {
    let keywords = Keywords::of(&[Keyword::Haste, Keyword::Flying, Keyword::Haste]);
    assert_eq!(
        serde_json::to_string(&keywords).unwrap(),
        r#"["flying","haste"]"#
    );
    assert_eq!(serde_json::to_string(&Keywords::default()).unwrap(), "[]");
    let existing_keywords = Keywords::of(&[
        Keyword::Indestructible,
        Keyword::Hexproof,
        Keyword::Menace,
        Keyword::Defender,
        Keyword::Lifelink,
        Keyword::Deathtouch,
        Keyword::DoubleStrike,
        Keyword::FirstStrike,
        Keyword::Trample,
        Keyword::Vigilance,
        Keyword::Flash,
        Keyword::Haste,
        Keyword::Reach,
        Keyword::Flying,
    ]);
    assert_eq!(
        serde_json::to_string(&existing_keywords).unwrap(),
        r#"["flying","reach","haste","flash","vigilance","trample","first_strike","double_strike","deathtouch","lifelink","defender","menace","hexproof","indestructible"]"#
    );
}

fn interactive_deck() -> BTreeMap<String, usize> {
    BTreeMap::from([
        ("Island".to_string(), 12),
        ("Mountain".to_string(), 12),
        ("Gray Ogre".to_string(), 6),
        ("Wind Drake".to_string(), 6),
        ("Man-o'-War".to_string(), 4),
        ("Raging Goblin".to_string(), 4),
        ("Lightning Bolt".to_string(), 6),
        ("Counterspell".to_string(), 4),
        ("Ancestral Recall".to_string(), 3),
        ("Pyroclasm".to_string(), 3),
    ])
}

fn make_game(seed: u64) -> Game {
    Game::new(
        vec![
            managym::PlayerConfig::new("hero", interactive_deck()),
            managym::PlayerConfig::new("villain", interactive_deck()),
        ],
        seed,
        true,
    )
}

#[test]
fn independently_built_seeded_traces_have_the_same_hash() {
    let mut left = make_game(0x5eed);
    let mut right = make_game(0x5eed);

    for step in 0..256_usize {
        assert_eq!(
            left.state.deterministic_hash(),
            right.state.deterministic_hash(),
            "state hash diverged at fixed-action step {step}"
        );
        assert_eq!(left.is_game_over(), right.is_game_over(), "step {step}");
        if left.is_game_over() {
            return;
        }

        let left_count = left.action_space().unwrap().actions.len();
        let right_count = right.action_space().unwrap().actions.len();
        assert_eq!(left_count, right_count, "step {step}");
        let action = (step.wrapping_mul(37).wrapping_add(11)) % left_count;
        assert_eq!(
            left.step(action).expect("left fixed-action step"),
            right.step(action).expect("right fixed-action step"),
            "step {step}"
        );
    }
}

#[test]
fn clone_and_allocation_addresses_do_not_change_the_hash() {
    let game = make_game(11);
    let clone = game.clone();

    assert_ne!(game.state.objects.as_ptr(), clone.state.objects.as_ptr());
    assert_eq!(
        game.state.deterministic_hash(),
        clone.state.deterministic_hash()
    );

    let reallocated = ContentPack::default();
    assert_eq!(
        game.state.deterministic_hash(),
        game.state.deterministic_hash_over(&reallocated)
    );
}

#[test]
fn entry_history_preserves_appearances_and_controllers_across_forks() {
    let mut root = make_game(17);
    let land = |game: &Game, player| {
        *game
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .find(|&&id| game.state[id].name == "Mountain")
            .unwrap()
    };
    let first = root.move_object(land(&root, PlayerId(0)), ZoneType::Battlefield);
    let in_hand = root.move_object(first, ZoneType::Hand);
    let root_hash = root.state.deterministic_hash();
    let mut writer = root.clone();
    let mut rollover = root.clone();
    let second = writer.move_object(land(&writer, PlayerId(1)), ZoneType::Battlefield);
    let returned = writer.move_object(in_hand, ZoneType::Battlefield);
    let entries = &writer.state.turn.entered_this_turn;
    assert_eq!(
        entries.as_slice(),
        &[
            (first, PlayerId(0)),
            (second, PlayerId(1)),
            (returned, PlayerId(0))
        ]
    );
    assert_eq!(writer.object_lki(first).unwrap().controller, PlayerId(0));
    let writer_hash = writer.state.deterministic_hash();

    // The returned land shares a slot with the departed one. Only the
    // incarnation in the first record changes in this hash comparison.
    let mut wrong_history = writer.clone();
    wrong_history.state.turn.entered_this_turn.make_mut()[0].0 = returned;
    assert_ne!(writer_hash, wrong_history.state.deterministic_hash());

    assert_eq!(rollover.state.deterministic_hash(), root_hash);
    let turn = rollover.state.turn.turn_number;
    while rollover.state.turn.turn_number == turn {
        rollover.state.turn.advance_step();
    }
    assert!(rollover.state.turn.entered_this_turn.is_empty());
    assert_eq!(
        root.state.turn.entered_this_turn.as_slice(),
        &[(first, PlayerId(0))]
    );
    assert_eq!(root.state.deterministic_hash(), root_hash);
    assert_eq!(writer.state.deterministic_hash(), writer_hash);
}

#[test]
fn hashing_does_not_advance_rng() {
    let game = make_game(13);
    let mut expected_rng = game.state.rng.clone();
    let expected_next = expected_rng.next_u64();

    let first = game.state.deterministic_hash();
    let second = game.state.deterministic_hash();
    let mut actual_rng = game.state.rng.clone();

    assert_eq!(first.version(), MATCH_STATE_HASH_VERSION);
    assert_eq!(first, second);
    assert_eq!(actual_rng.next_u64(), expected_next);
}

#[test]
fn meaningful_mutable_facts_change_the_hash() {
    let game = make_game(17);
    let baseline = game.state.deterministic_hash();

    let mut life = game.clone();
    life.state.players[0].life -= 1;
    assert_ne!(baseline, life.state.deterministic_hash());

    let mut library_order = game.clone();
    library_order
        .state
        .zones
        .swap(ZoneType::Library, PlayerId(0), 0, 1);
    assert_ne!(baseline, library_order.state.deterministic_hash());

    let mut definition = game.clone();
    let object = game.state.zones.latest().next().unwrap();
    let original_id = definition.state[object].definition_id;
    definition.state[object].definition_id =
        CardDefId((original_id.0 + 1) % default_content_pack().len() as u32);
    assert_ne!(baseline, definition.state.deterministic_hash());

    let mut previous_cast = game.clone();
    Arc::make_mut(&mut previous_cast.state.turn.casts).previous =
        Some(Arc::new(managym::flow::turn::CompletedTurn {
            active_player: PlayerId(0),
            casts: Default::default(),
            unidentified: [0; 2],
            history: Default::default(),
        }));
    let without_previous_cast = previous_cast.state.deterministic_hash();
    assert_ne!(baseline, without_previous_cast);
    let casts = Arc::make_mut(&mut previous_cast.state.turn.casts);
    let previous = Arc::make_mut(casts.previous.as_mut().unwrap());
    previous.casts[0].push(RecordedCast {
        object,
        profile: SpellProfile::Front,
        outside_hand: false,
        ordinal: 0,
    });
    assert_ne!(
        without_previous_cast,
        previous_cast.state.deterministic_hash()
    );
    assert_eq!(baseline, game.state.deterministic_hash());

    let mut rng = game.clone();
    rng.state.rng = ChaCha8Rng::seed_from_u64(0xd1ff_e2e1);
    assert_ne!(baseline, rng.state.deterministic_hash());

    let mut allocation_watermark = game.clone();
    allocation_watermark.state.id_gen.next_id();
    assert_ne!(baseline, allocation_watermark.state.deterministic_hash());
}

#[test]
fn content_schema_and_referenced_definitions_change_the_hash() {
    let game = make_game(19);
    let baseline = game.state.deterministic_hash();

    let mut schema_pack = default_content_pack().clone();
    schema_pack.schema_version += 1;
    assert_ne!(baseline, game.state.deterministic_hash_over(&schema_pack));

    let unrelated = CardDefinition {
        printed: PrintedCharacteristics {
            name: "State Hash Test Definition".to_string(),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut extended = default_content_pack().clone();
    extended.register_card(unrelated.clone());
    assert_eq!(baseline, game.state.deterministic_hash_over(&extended));

    let referenced = CardDefinition {
        key: "fixture.reference",
        printed: PrintedCharacteristics {
            name: "State Hash Reference".to_string(),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut original = default_content_pack().clone();
    original.register_card(referenced.clone());
    extended.register_card(referenced.clone());
    let original_id = original.definition_id(&referenced.name).unwrap();
    let shifted_id = extended.definition_id(&referenced.name).unwrap();
    assert_ne!(original_id, shifted_id);

    let object = game.state.zones.latest().next().unwrap();
    let mut state = game.state.clone();
    state[object].definition_id = original_id;
    let reference_hash = state.deterministic_hash_over(&original);
    state[object].definition_id = shifted_id;
    assert_eq!(reference_hash, state.deterministic_hash_over(&extended));

    let mut changed = default_content_pack().clone();
    changed.register_card(unrelated);
    let mut revised = referenced;
    revised.printed.power = Some(3);
    changed.register_card(revised);
    assert_ne!(reference_hash, state.deterministic_hash_over(&changed));

    // Check references that occur only in a map key or in an exact-id tuple.
    let mut original_state = game.state.clone();
    let mut shifted_state = game.state.clone();
    original_state.players[0].known_hand.insert(original_id, 1);
    shifted_state.players[0].known_hand.insert(shifted_id, 1);
    let hand_hash = original_state.deterministic_hash_over(&original);
    assert_eq!(hand_hash, shifted_state.deterministic_hash_over(&extended));
    assert_ne!(hand_hash, shifted_state.deterministic_hash_over(&changed));

    original_state.players[0].known_hand.remove(&original_id);
    shifted_state.players[0].known_hand.remove(&shifted_id);
    original_state
        .turn
        .ability_uses_this_turn
        .insert(AbilityKey::printed(object, original_id, 0), 1);
    shifted_state
        .turn
        .ability_uses_this_turn
        .insert(AbilityKey::printed(object, shifted_id, 0), 1);
    let trigger_hash = original_state.deterministic_hash_over(&original);
    assert_eq!(
        trigger_hash,
        shifted_state.deterministic_hash_over(&extended)
    );
    assert_ne!(
        trigger_hash,
        shifted_state.deterministic_hash_over(&changed)
    );
}

#[test]
fn card_names_are_compatibility_data_not_state_identity() {
    let game = make_game(23);
    let mut renamed = game.clone();
    let first = renamed.state.object_of(game.state.players[0].deck[0]);
    renamed.state[first].name = "Compatibility-only rename".to_string();

    assert_eq!(
        game.state.deterministic_hash(),
        renamed.state.deterministic_hash()
    );
}

#[test]
fn stack_identity_is_typed_while_legacy_serialization_is_preserved() {
    let mut spell = SpellOnStack {
        profile: Default::default(),
        leave_stack: managym::state::permission::LeaveStack::Normal,
        cast_from: Some(managym::state::zone::ZoneType::Hand),
        from_prepared: false,
        id: PublicId(101),
        object: make_game(23).state.zones.latest().nth(3).unwrap(),
        controller: PlayerId(0),
        source_definition_id: CardDefId(7),
        targets: Vec::new(),
        target_req_indices: Vec::new(),
        target_divisions: Vec::new(),
        kicked: false,
        x: 0,
        replicate: 0,
        casualty: Vec::new(),
        conspire: 0,
        spent: Default::default(),
        extra_entry_counters: None,
        chosen_modes: Vec::new(),
        sneak_defender: None,
    };
    let stack_object = StackObject::Spell(spell.clone());

    let typed: CardDefId = spell.source_definition_id;
    assert_eq!(typed, CardDefId(7));
    assert_eq!(stack_object.source_definition_id(), Some(CardDefId(7)));
    assert_eq!(stack_object.source_card_registry_key(), Some(PublicId(7)));

    let serialized = serde_json::to_value(&spell).expect("stack spell serializes");
    assert_eq!(serialized.get("mode"), Some(&serde_json::Value::Null));
    spell.chosen_modes.push(2);
    assert_eq!(serde_json::to_value(&spell).unwrap()["mode"], 2);
    spell.chosen_modes.push(4);
    let multiple = serde_json::to_value(&spell).unwrap();
    assert!(multiple.get("mode").is_none());
    assert_eq!(multiple["chosen_modes"], serde_json::json!([2, 4]));
    assert_eq!(serialized["source_card_registry_key"], 7);
    assert!(serialized.get("source_definition_id").is_none());
}

#[test]
fn canonical_hash_source_has_no_compatibility_or_formatting_dispatch() {
    let source = include_str!("../src/state/hash.rs");
    for forbidden in [".name", ".registry_key", "as_ptr", "{:?}"] {
        assert!(
            !source.contains(forbidden),
            "canonical hash source must not contain {forbidden}"
        );
    }
    assert!(source.contains("definition_id: CardDefId"));
    assert!(source.contains("let GameState {"));
    assert!(!source.contains(".. } = state"));
}

#[test]
fn pending_turn_and_combat_schedules_are_part_of_match_identity() {
    let baseline = make_game(17);
    let hash = baseline.state.deterministic_hash();
    let mut first = baseline.clone();
    first.state.turn.extra_turns = vec![
        managym::flow::turn::ExtraTurn::plain(PlayerId(0)),
        managym::flow::turn::ExtraTurn::plain(PlayerId(1)),
    ]
    .into();
    assert_ne!(first.state.deterministic_hash(), hash);
    let mut reordered = first.clone();
    reordered.state.turn.extra_turns.make_mut().reverse();
    assert_ne!(
        first.state.deterministic_hash(),
        reordered.state.deterministic_hash()
    );
    let mut resumed = first.clone();
    resumed.state.turn.resume_with = Some(PlayerId(1));
    assert_ne!(
        resumed.state.deterministic_hash(),
        first.state.deterministic_hash()
    );
    let mut combat = baseline.clone();
    combat
        .state
        .turn
        .additional_combats
        .push(managym::flow::turn::AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    assert_ne!(combat.state.deterministic_hash(), hash);
    combat.state.turn.additional_combats.make_mut()[0].attackers =
        Some(managym::state::predicate::CardPredicate::creature());
    let restricted = combat.state.deterministic_hash();
    combat.state.turn.combat_attackers = Some(Box::new(
        managym::state::predicate::CardPredicate::creature(),
    ));
    assert_ne!(combat.state.deterministic_hash(), restricted);

    let mut declined = baseline.clone();
    declined.state.combat = Some(Box::default());
    let empty_combat_hash = declined.state.deterministic_hash();
    declined
        .state
        .combat
        .as_mut()
        .unwrap()
        .declined_attackers
        .push(managym::state::game_object::PermanentId(0));
    let declined_att_hash = declined.state.deterministic_hash();
    assert_ne!(declined_att_hash, empty_combat_hash);
    declined
        .state
        .combat
        .as_mut()
        .unwrap()
        .declined_blockers
        .push(managym::state::game_object::PermanentId(1));
    assert_ne!(declined.state.deterministic_hash(), declined_att_hash);
}

#[test]
fn match_state_hash_distinguishes_graveyard_arrival_origins() {
    let baseline = make_game(17);
    let card = baseline.state.zones.latest().next().unwrap();
    let mut hashes = BTreeSet::from([baseline.state.deterministic_hash()]);
    for origin in [
        GraveyardArrival::Other,
        GraveyardArrival::Battlefield,
        GraveyardArrival::Discarded,
    ] {
        let mut game = baseline.clone();
        game.state.turn.record_graveyard_arrival(card, origin);
        assert!(hashes.insert(game.state.deterministic_hash()), "{origin:?}");
    }
}

#[test]
fn retained_links_are_outside_serialized_copy_effects() {
    use managym::state::{ability::AbilitySet, effect::CopyEffect};

    let plain = CopyEffect {
        of: CardDefId(7),
        exceptions: Vec::new(),
        linked_sets: Vec::new(),
    };
    let linked = CopyEffect {
        linked_sets: vec![(0, AbilitySet::Printed(CardDefId(7)))],
        ..plain.clone()
    };
    assert_ne!(plain, linked);
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::to_value(&linked).unwrap()
    );
}

#[test]
fn printed_ability_carriers_and_effective_trigger_tokens_omit_grant_identity() {
    use managym::{
        flow::trigger::{PendingTrigger, TriggerId},
        state::{
            ability::{
                Ability, AbilityOrigin, EffectiveTrigger, GrantKey, TriggerCondition,
                TriggerSubject,
            },
            card::{AbilityGrant, AttachedGrant},
            game_object::{AbilitySource, PermanentId},
            stack_object::{ActivatedAbilityOnStack, TriggeredAbilityOnStack},
        },
    };

    let object = make_game(23).state.zones.latest().nth(3).unwrap();
    let key = GrantKey::new(Some(PermanentId(2)), Timestamp(9), Some(1));

    let mut activated = ActivatedAbilityOnStack {
        effects: Vec::new(),
        copiable_ability: None,
        program: false,
        cant_be_copied: false,
        source_transforms: 0,
        inherited_from: None,
        id: PublicId(10),
        controller: PlayerId(0),
        source_definition_id: CardDefId(7),
        source_object: object,
        ability_index: 0,
        targets: Vec::new(),
        target_req_indices: Vec::new(),
        target_divisions: Vec::new(),
        attached: None,
        x: 0,
        linked_set: None,
        loyalty_change: None,
        acquired: None,
        paid: Default::default(),
    };
    let printed_act = serde_json::to_value(&activated).unwrap();
    assert!(printed_act.get("acquired").is_none());
    assert!(printed_act.get("ability_set").is_none());
    activated.acquired = Some(AbilityGrant {
        key,
        attachment: None,
    });
    assert_eq!(
        serde_json::to_value(&activated).unwrap()["acquired"],
        serde_json::json!({ "key": key })
    );
    activated.acquired.as_mut().unwrap().attachment = Some(AttachedGrant {
        grantor: object,
        index: 1,
    });
    assert_eq!(
        serde_json::to_value(&activated).unwrap()["acquired"],
        serde_json::json!({
            "key": key,
            "attachment": { "grantor": managym::state::game_object::Exact(&object), "index": 1 }
        })
    );

    let mut triggered = TriggeredAbilityOnStack {
        follows_departure: false,
        inherited_from: None,
        source_face: None,
        program: false,
        triggering_amount: 0,
        remembered: Vec::new(),
        source_transforms: 0,
        id: PublicId(11),
        controller: PlayerId(0),
        source_identity: Some(AbilitySource::new(object, Some(object))),
        source_lki: None,
        source_definition_id: Some(CardDefId(7)),
        ability_index: 0,
        targets: Vec::new(),
        target_req_indices: Vec::new(),
        target_divisions: Vec::new(),
        context: None,
        departed: None,
        player: None,
        kicked: false,
        x: 0,
        spent: Default::default(),
        chosen_modes: Vec::new(),
        inline: None,
        acquired: None,
    };
    let printed_trig = serde_json::to_value(&triggered).unwrap();
    assert!(printed_trig.get("acquired").is_none());
    assert!(printed_trig.get("ability_set").is_none());
    assert!(printed_trig.get("intervening_if").is_none());
    assert!(printed_trig.get("departed_spell").is_none());
    triggered.acquired = Some(key);
    assert!(serde_json::to_value(&triggered)
        .unwrap()
        .get("acquired")
        .is_some());

    let mut pending = PendingTrigger::new(
        TriggerId(0),
        PlayerId(0),
        AbilitySource::new(object, Some(object)),
        0,
    );
    let printed_pending = serde_json::to_value(&pending).unwrap();
    assert!(printed_pending.get("acquired").is_none());
    assert!(printed_pending.get("ability_set").is_none());
    assert!(printed_pending.get("intervening_if").is_none());
    assert!(printed_pending.get("departed_spell").is_none());
    pending.acquired = Some(key);
    assert!(serde_json::to_value(&pending)
        .unwrap()
        .get("acquired")
        .is_some());

    let once_ability = Ability::Triggered {
        condition: TriggerCondition::OnceEachTurn {
            condition: Box::new(TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
                per: managym::state::ability::Per::Object,
            }),
        },
        intervening_if: None,
        program: Vec::new().into(),
    };
    let acquired_eff = EffectiveTrigger {
        inherited_from: None,
        origin: AbilityOrigin::Permanent(PermanentId(2)),
        acquired: Some(AbilityGrant {
            key,
            attachment: None,
        }),
        slot: 3,
        ability: once_ability,
        program: false,
    };
    let eff_json = serde_json::to_value(&acquired_eff).unwrap();
    assert!(eff_json.get("acquired").is_none());
    assert!(eff_json.get("slot").is_none());
}
