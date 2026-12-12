use managym::experience::{PresentationKind, ProtocolV1ConformanceBundle, ProtocolVersion};
use schemars::schema_for;

const FIXTURE: &str = include_str!("../../protocol/fixtures/bolt-target.json");
const CHECKED_IN_SCHEMA: &str = include_str!("../../protocol/experience-v1.schema.json");

#[test]
fn bolt_target_bundle_round_trips_through_rust_authority_types() {
    let source: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
    let bundle: ProtocolV1ConformanceBundle =
        serde_json::from_value(source.clone()).expect("fixture conforms to Rust wire types");

    assert_eq!(bundle.recovery.protocol, ProtocolVersion(1));
    assert_eq!(bundle.recovery.frame.protocol, ProtocolVersion(1));
    assert_eq!(bundle.command.match_id, bundle.recovery.frame.match_id);
    assert_eq!(
        bundle.command.expected_revision,
        bundle.recovery.frame.revision
    );
    assert_eq!(
        Some(bundle.command.prompt_id),
        bundle
            .recovery
            .frame
            .prompt
            .as_ref()
            .map(|prompt| prompt.id)
    );
    assert!(bundle
        .recovery
        .frame
        .offers
        .iter()
        .any(|offer| offer.id == bundle.command.offer_id));
    assert_eq!(bundle.recovery.presentation_cursor.0, 900);
    for (offset, event) in bundle.recovery.presentation_tail.iter().enumerate() {
        assert_eq!(event.seq.0, 900 + offset as u64);
    }
    assert!(matches!(
        bundle.recovery.presentation_tail.as_slice(),
        [
            managym::experience::PresentationEvent {
                kind: PresentationKind::Cast { .. },
                ..
            },
            managym::experience::PresentationEvent {
                kind: PresentationKind::Targeted { .. },
                ..
            },
            managym::experience::PresentationEvent {
                kind: PresentationKind::Resolved { .. },
                ..
            },
            managym::experience::PresentationEvent {
                kind: PresentationKind::Damage { .. },
                ..
            },
            managym::experience::PresentationEvent {
                kind: PresentationKind::Destroyed { .. },
                ..
            },
            managym::experience::PresentationEvent {
                kind: PresentationKind::Died { .. },
                ..
            }
        ]
    ));

    let round_trip = serde_json::to_value(bundle).expect("bundle serializes");
    assert_eq!(round_trip, source);
}

#[test]
fn curated_asset_pack_reference_round_trips_through_rust_authority_types() {
    let mut source: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
    source["recovery"]["frame"]["asset_pack"] = serde_json::json!({
        "id": "tla-ur-lessons-vs-gw-allies",
        "version": "1",
        "manifest_sha256": "f5816a2792a67a79dc7e1f02e1d71c6296e56537cacd25f24328c7d6104ee787"
    });

    let bundle: ProtocolV1ConformanceBundle =
        serde_json::from_value(source.clone()).expect("asset pack reference conforms");
    let asset_pack = bundle
        .recovery
        .frame
        .asset_pack
        .as_ref()
        .expect("curated frame retains its pack reference");
    assert_eq!(asset_pack.id, "tla-ur-lessons-vs-gw-allies");
    assert_eq!(asset_pack.version, "1");

    let round_trip = serde_json::to_value(bundle).expect("bundle serializes");
    assert_eq!(round_trip, source);
}

#[test]
fn presentation_catalog_labels_round_trip_through_rust_authority_types() {
    let mut source: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
    source["recovery"]["presentation_tail"][0]["labels"] = serde_json::json!({
        "objects": {"31:0": "Lightning Bolt"},
        "object_keys": {"31:0": "lea.lightning_bolt"},
        "stacks": {"4001": "Lightning Bolt"},
        "stack_keys": {"4001": "lea.lightning_bolt"},
    });
    let bundle: ProtocolV1ConformanceBundle =
        serde_json::from_value(source.clone()).expect("catalog labels conform");
    assert_eq!(serde_json::to_value(bundle).unwrap(), source);
}

#[test]
fn unsupported_protocol_versions_fail_at_the_rust_boundary() {
    let invalid = FIXTURE.replacen("\"protocol\": 1", "\"protocol\": 2", 1);
    let error = serde_json::from_str::<ProtocolV1ConformanceBundle>(&invalid)
        .expect_err("protocol 2 must not parse as protocol v1");
    assert!(error
        .to_string()
        .contains("unsupported experience protocol"));
}

#[test]
fn required_nullable_fields_and_closed_presentation_kinds_are_enforced() {
    let source: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
    let mut missing_cursor = source.clone();
    missing_cursor["recovery"]
        .as_object_mut()
        .expect("recovery object")
        .remove("presentation_cursor");
    serde_json::from_value::<ProtocolV1ConformanceBundle>(missing_cursor)
        .expect_err("presentation cursor is required");

    for (parent_pointer, field) in [
        ("/recovery", "checkpoint"),
        ("/recovery/frame", "prompt"),
        ("/recovery/frame", "winner"),
        ("/recovery/frame/offers/0", "source"),
        ("/recovery/frame/offers/0", "help"),
        ("/recovery/presentation_tail/0", "caused_by"),
        ("/recovery/presentation_tail/0", "sound"),
        ("/recovery/presentation_tail/3/kind", "source"),
    ] {
        let mut invalid = source.clone();
        invalid
            .pointer_mut(parent_pointer)
            .and_then(serde_json::Value::as_object_mut)
            .expect("fixture parent object")
            .remove(field);
        assert!(
            serde_json::from_value::<ProtocolV1ConformanceBundle>(invalid).is_err(),
            "missing {parent_pointer}/{field} must fail"
        );
    }

    let mut unknown = source;
    unknown["recovery"]["presentation_tail"][0]["kind"]["client_only"] = serde_json::json!(true);
    serde_json::from_value::<ProtocolV1ConformanceBundle>(unknown).unwrap_err();
}

#[test]
fn checked_in_schema_is_generated_from_the_rust_authority() {
    let schema = schema_for!(ProtocolV1ConformanceBundle);
    let mut generated = serde_json::to_string_pretty(&schema).expect("schema serializes");
    generated.push('\n');
    assert!(
        CHECKED_IN_SCHEMA == generated,
        "protocol/experience-v1.schema.json is stale (doc comments are its descriptions). From the \
         repository root:\n  cargo run --manifest-path managym/Cargo.toml -p managym \
         --example export_experience_protocol -- \"$PWD/protocol/experience-v1.schema.json\""
    );
}

#[test]
fn permanent_details_round_trip_alongside_historical_permanents() {
    use managym::experience::LegacyPermanentView;
    use serde_json::{from_value, json, to_value};

    let mut row = json!({
        "id": 7, "name": "Platypus-Bear", "controller_id": 1, "damage": 0,
        "summoning_sick": false, "tapped": false, "power": 3, "toughness": 3,
        "base_power": 3, "base_toughness": 3, "plus1_counters": 0,
        "keywords": ["defender"],
    });
    let round_trip = |row: &serde_json::Value| {
        to_value(from_value::<LegacyPermanentView>(row.clone()).unwrap()).unwrap()
    };
    assert_eq!(round_trip(&row), row);
    row["definition_key"] = json!("tla.platypus_bear");
    row["attacks_despite_defender"] = json!(true);
    row["restrictions"] = json!([{"kind": "cant_block"}]);
    row["keyword_grants"] = json!({"menace": {"source": "Sokka"}});
    row["keyword_abilities"] = json!([{"label": "Prowess", "granted": true, "source": "Sokka"}]);
    row["remaining_activated_abilities"] =
        json!([{"label": "{T}: Add {R}", "granted": true, "source": "Magus of the Moon"}]);
    assert_eq!(round_trip(&row), row);
    for colors in [json!(["Blue", "Red"]), json!([])] {
        row["colors"] = colors;
        assert_eq!(round_trip(&row), row);
    }
    row["unknown_detail"] = json!(true);
    assert!(from_value::<LegacyPermanentView>(row).is_err());
}

fn forest_card() -> serde_json::Value {
    serde_json::json!({
        "id": 8, "registry_key": 3, "name": "Forest", "zone": "HAND",
        "owner_id": 1, "power": 0, "toughness": 0, "mana_value": 0,
        "types": {
            "is_land": true, "is_creature": false, "is_spell": false,
            "is_artifact": false, "is_enchantment": false, "is_planeswalker": false,
            "is_battle": false,
        },
    })
}

#[test]
fn card_definition_key_round_trips_when_present() {
    use managym::experience::LegacyCardView;
    use serde_json::{from_value, json, to_value};

    let mut row = forest_card();
    let round_trip = |row: &serde_json::Value| {
        to_value(from_value::<LegacyCardView>(row.clone()).unwrap()).unwrap()
    };
    assert_eq!(round_trip(&row), row);
    row["definition_key"] = json!("lands.forest");
    assert_eq!(round_trip(&row), row);
}

#[test]
fn graveyard_arrival_flags_round_trip_and_omit_false() {
    use managym::experience::LegacyCardView;
    use serde_json::{from_value, json, to_value};

    let mut card = forest_card();
    card["zone"] = json!("GRAVEYARD");
    let round_trip = |row: &serde_json::Value| {
        to_value(from_value::<LegacyCardView>(row.clone()).unwrap()).unwrap()
    };
    let flags = [
        "put_into_graveyard_this_turn",
        "from_battlefield_this_turn",
        "discarded_this_turn",
    ];
    let legacy = card.clone();
    for flag in flags {
        card[flag] = json!(false);
    }
    assert_eq!(round_trip(&card), legacy);

    card = legacy;
    card[flags[0]] = json!(true);
    assert_eq!(round_trip(&card), card);
    for flag in &flags[1..] {
        let mut with_origin = card.clone();
        with_origin[*flag] = json!(true);
        assert_eq!(round_trip(&with_origin), with_origin);
    }
    card["unknown_arrival"] = json!(true);
    assert!(from_value::<LegacyCardView>(card).is_err());
}

#[test]
fn interaction_offer_aliases_omit_when_empty_and_round_trip_when_present() {
    use managym::experience::InteractionOffer;
    use serde_json::{from_value, json, to_value};

    let source: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
    let offer_json = source["recovery"]["frame"]["offers"][0].clone();
    assert!(offer_json.get("aliases").is_none());
    let plain: InteractionOffer =
        from_value(offer_json.clone()).expect("offer without aliases parses");
    assert!(plain.aliases.is_empty());
    assert_eq!(to_value(&plain).unwrap(), offer_json);

    let mut with_aliases = offer_json;
    with_aliases["aliases"] = json!([
        { "kind": "object", "id": { "entity": 42, "incarnation": 0 } }
    ]);
    let parsed: InteractionOffer =
        from_value(with_aliases.clone()).expect("offer with aliases parses");
    assert_eq!(parsed.aliases.len(), 1);
    assert_eq!(
        parsed.aliases[0],
        managym::experience::SubjectRef::Object {
            id: managym::experience::ObjectRenderId {
                entity: 42,
                incarnation: 0,
            }
        }
    );
    assert_eq!(to_value(&parsed).unwrap(), with_aliases);
}
