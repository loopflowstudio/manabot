// semantic_conformance_tests.rs
// Checked replay, property, metamorphic, and Phase evidence for the current rules.

use std::{collections::BTreeSet, path::Path};

use managym::conformance::{
    fuzz, generate_case, replay_receipt, validate_contract_root, validate_phase_matrix,
    verify_metamorphic, verify_properties, CaseSpec, Evidence, Manifest, Orientation, PhaseMatrix,
    CONTRACT_ID, PHASE_REVISION,
};

const ROOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../conformance/semantic-kernel-w17-v6"
);

// Each recorded game regenerates the reference/optimized lockstep once. Its
// digest pins every checkpoint and command. The public-handoff test below
// checks serialized replay separately, avoiding a duplicate full traversal
// of the largest boards within one 300-second test.
macro_rules! frozen_cases {
    ($($test:ident => $id:literal),+ $(,)?) => {
        const FROZEN_CASE_IDS: &[&str] = &[$($id),+];
        $(#[test]
        fn $test() {
            check_frozen_case($id);
        })+
    };
}

frozen_cases! {
    frozen_ur_vs_gw_5eed => "ur-vs-gw-5eed",
    frozen_gw_vs_ur_5eee => "gw-vs-ur-5eee",
    frozen_ur_vs_gw_5eef => "ur-vs-gw-5eef",
    frozen_gw_vs_ur_5ef0 => "gw-vs-ur-5ef0",
    frozen_elemental_161 => "elemental-161",
    frozen_elemental_162 => "elemental-162",
    frozen_elemental_163 => "elemental-163",
    frozen_elemental_164 => "elemental-164",
    frozen_sacrifice_162 => "sacrifice-162",
    frozen_sacrifice_163 => "sacrifice-163",
    frozen_temur_163 => "temur-163",
    frozen_temur_164 => "temur-164",
    frozen_elemental_world_gr_vs_ug => "elemental-world-gr_vs_ug",
    frozen_elemental_world_ug_vs_gr => "elemental-world-ug_vs_gr",
}

fn manifest() -> Manifest {
    serde_json::from_slice(include_bytes!(
        "../../conformance/semantic-kernel-w17-v6/manifest.json"
    ))
    .expect("pinned manifest")
}

fn evidence() -> Evidence {
    serde_json::from_slice(include_bytes!(
        "../../conformance/semantic-kernel-w17-v6/evidence.json"
    ))
    .expect("pinned evidence")
}

fn check_frozen_case(id: &str) {
    let manifest = manifest();
    let spec = manifest.cases.iter().find(|case| case.id == id).unwrap();
    let case = generate_case(spec).expect("regenerated frozen case");
    let evidence = evidence();
    let expected = evidence
        .replays
        .iter()
        .find(|case| case.case_id == id)
        .unwrap();
    // The historical trace_sha256 name holds BLAKE3 over the entire case:
    // every decision checkpoint, command, event boundary and state hash.
    let bytes = serde_json::to_vec(&case).unwrap();
    assert_eq!(
        blake3::hash(&bytes).to_hex().as_str(),
        expected.trace_sha256,
        "{id} drifted; after an intended change, run ./scripts/record-conformance"
    );
    assert_eq!(
        case.final_checkpoint.state_hash, expected.final_state_hash,
        "{id}"
    );
}

#[test]
fn frozen_case_inventory_covers_the_complete_manifest_and_evidence() {
    validate_contract_root(Path::new(ROOT)).expect("conformance contract");
    let manifest = manifest();
    let evidence = evidence();
    let tested: BTreeSet<_> = FROZEN_CASE_IDS.iter().copied().collect();
    let declared: BTreeSet<_> = manifest.cases.iter().map(|case| case.id.as_str()).collect();
    let recorded: BTreeSet<_> = evidence
        .replays
        .iter()
        .map(|case| case.case_id.as_str())
        .collect();
    assert_eq!(tested.len(), FROZEN_CASE_IDS.len());
    assert_eq!(declared.len(), manifest.cases.len());
    assert_eq!(recorded.len(), evidence.replays.len());
    assert_eq!(tested, declared);
    assert_eq!(tested, recorded);
    assert_eq!(
        FROZEN_CASE_IDS,
        manifest
            .cases
            .iter()
            .map(|case| case.id.as_str())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        FROZEN_CASE_IDS,
        evidence
            .replays
            .iter()
            .map(|case| case.case_id.as_str())
            .collect::<Vec<_>>()
    );
    assert_eq!(manifest.fuzz, evidence.fuzz);
    assert_eq!(evidence.schema_version, manifest.schema_version);
    assert_eq!(evidence.contract_id, manifest.contract_id);
}

#[test]
fn regenerated_case_replays_through_the_public_handoff() {
    let spec = CaseSpec {
        id: "ur-vs-gw-5eed".to_string(),
        orientation: Orientation::UrLessonsVsGwAllies,
        game_seed: 24301,
        choice_seed: 49374,
        max_commands: 2000,
    };
    let case = generate_case(&spec).expect("generated case");
    assert_ne!(
        case.content_digest,
        managym::cards::content_pack::default_content_pack().content_digest()
    );
    let path = std::env::temp_dir().join(format!(
        "semantic-conformance-handoff-{}.json",
        std::process::id()
    ));
    std::fs::write(&path, serde_json::to_vec(&case).expect("case JSON")).expect("write case");
    let message = replay_receipt(&path).expect("regenerated replay receipt");
    std::fs::remove_file(&path).expect("remove case");
    assert!(message.contains("ur-vs-gw-5eed"));
}

#[test]
fn seeded_semantic_tapes_are_deterministic_and_isolated() {
    let spec = CaseSpec {
        id: "property-probe".to_string(),
        orientation: Orientation::UrLessonsVsGwAllies,
        game_seed: 0x5eed,
        choice_seed: 0xc0de,
        max_commands: 96,
    };
    verify_properties(&spec).expect("seeded replay properties");
}

#[test]
fn content_allocations_are_metamorphic() {
    verify_metamorphic(Orientation::GwAlliesVsUrLessons, 0x5eee, 0xc0df, 96)
        .expect("metamorphic trace");
}

#[test]
fn phase_matrix_is_exactly_pinned_and_explicit() {
    let bytes =
        std::fs::read(Path::new(ROOT).join("phase-overlap.json")).expect("Phase overlap matrix");
    let matrix: PhaseMatrix = serde_json::from_slice(&bytes).expect("valid Phase matrix JSON");
    validate_phase_matrix(&matrix).expect("checked Phase matrix");
    assert_eq!(matrix.phase_revision, PHASE_REVISION);
    assert!(!matrix.mismatches.is_empty());
    assert_eq!(CONTRACT_ID, "manabot.semantic-kernel-conformance.v1");
}

#[test]
fn compiled_elemental_tapes_preserve_seeded_replay_and_exact_clone_isolation() {
    for orientation in [
        Orientation::ElementalLeftVsRight,
        Orientation::ElementalRightVsLeft,
    ] {
        let spec = CaseSpec {
            id: "elemental-property-probe".into(),
            orientation,
            game_seed: 161,
            choice_seed: 16100,
            max_commands: 96,
        };
        verify_properties(&spec).expect("compiled Elemental replay and clone contracts");
    }
}

#[test]
fn differential_checks_sample_each_fuzz_orientation() {
    let failures = std::env::temp_dir().join(format!("semantic-probes-{}", std::process::id()));
    // One case per fuzz orientation. The cap exercises both periodic samples
    // and a distinct final sample while history is checked at every command.
    let summary = fuzz(24301, 6, 33, &failures).expect("authored differential checks");
    assert_eq!(summary.cases, 6);
    assert_eq!(summary.commands, 6 * 33);
    assert_eq!(summary.probe_samples, 6 * 4);
}

#[test]
fn coverage_cli_resolves_programs_with_battlefield_graveyard_and_stack_targets() {
    use std::{fs, process::Command};

    let expected = [
        ("jou.banishing_light", "triggered"),
        ("lea.counterspell", "spell"),
        ("lea.lightning_bolt", "spell"),
        ("ody.recoup", "spell"),
        ("ody.zombify", "spell"),
    ];
    let keys = expected.map(|(definition, _)| definition).join(",");
    let root = std::env::temp_dir().join(format!("semantic-coverage-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let path = root.join("coverage.json");
    let summary = root.join("summary.md");
    let mut command = Command::new(env!("CARGO_BIN_EXE_semantic_conformance"));
    command.current_dir(&root);
    command.args([
        "coverage",
        "--cards",
        &keys,
        "--seed",
        "24305",
        "--max-commands",
        "128",
        "--report",
    ]);
    command
        .arg("coverage.json")
        .arg("--summary-md")
        .arg("summary.md")
        .arg("--failure-dir")
        .arg(root.join("failures"));
    let first = coverage_report(&mut command, &path);
    let markdown = fs::read_to_string(summary).unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(first["cases"], expected.len());
    assert!(markdown.starts_with(&format!(
        "# Ability Coverage\n\n{} cases, {} commands, 0 failures in ",
        first["cases"], first["commands"]
    )));
    assert!(markdown.contains("\n## Coverage\n\n"));
    assert!(markdown.contains("- spell: resolved: 4\n"));
    assert!(markdown.contains("- triggered: resolved: 1\n"));
    let cards = first["cards"].as_array().unwrap();
    assert_eq!(cards.len(), expected.len());
    for (definition, kind) in expected {
        let card = cards
            .iter()
            .find(|card| card["definition"] == definition)
            .unwrap();
        let ability = card["abilities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|ability| ability["kind"] == kind)
            .unwrap();
        assert_eq!(ability["status"], "resolved", "{definition}: {ability}");
        if definition == "lea.lightning_bolt" {
            assert_eq!(ability["counts"]["stacked"], 1);
            assert_eq!(ability["counts"]["resolved"], 1);
        }
    }
}

fn coverage_report(
    command: &mut std::process::Command,
    path: &std::path::Path,
) -> serde_json::Value {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    report.as_object_mut().unwrap().remove("elapsed_ms");
    assert_eq!(report["schema_version"], 2);
    for ranking in ["never_reached", "stacked_never_resolved"] {
        assert!(report.get(ranking).is_none());
        assert!(report[format!("{ranking}_by_kind")].is_array());
    }
    let resolved: u64 = report["totals"]
        .as_object()
        .unwrap()
        .values()
        .filter_map(|row| row["resolved"].as_u64())
        .sum();
    let rated: u64 = report["totals"]
        .as_object()
        .unwrap()
        .values()
        .flat_map(|row| {
            ["resolved", "stacked_never_resolved", "never_reached"]
                .into_iter()
                .filter_map(|status| row[status].as_u64())
        })
        .sum();
    assert!(String::from_utf8_lossy(&output.stdout)
        .contains(&format!("resolved {resolved}/{rated} rated")));
    report
}

#[test]
fn coverage_cli_repeats_a_set_and_preserves_the_card_row_across_scopes() {
    use std::{fs, process::Command};

    let root = std::env::temp_dir().join(format!("semantic-coverage-scope-{}", std::process::id()));
    let path = root.join("coverage.json");
    let run = |scope, selection| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_semantic_conformance"));
        command
            .args([
                "coverage",
                scope,
                selection,
                "--seed",
                "24301",
                "--max-commands",
                "128",
                "--report",
            ])
            .arg(&path)
            .arg("--failure-dir")
            .arg(root.join("failures"));
        coverage_report(&mut command, &path)
    };
    let set = run("--sets", "jou");
    assert_eq!(set["not_run"], serde_json::json!([]));
    assert_eq!(set, run("--sets", "jou"));
    let set_row = |key: &str| {
        set["cards"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["definition"] == key)
            .unwrap_or_else(|| panic!("missing {key} in jou coverage report"))
    };
    assert_eq!(
        set_row("jou.dictate_of_kruphix")["abilities"][0]["status"],
        "resolved"
    );
    for key in [
        "jou.dictate_of_kruphix",
        "jou.temple_of_epiphany",
        "jou.temple_of_malady",
    ] {
        let single = run("--cards", key);
        assert_eq!(set_row(key), &single["cards"][0], "{key}");
    }

    // Garruk enters with loyalty from the rules and resolves a printed
    // activation. Only the activation has a printed coverage coordinate.
    let garruk = run("--cards", "fra.garruk_curse_breaker");
    let abilities = garruk["cards"][0]["abilities"].as_array().unwrap();
    assert!(abilities
        .iter()
        .any(|ability| { ability["kind"] == "activated" && ability["status"] == "resolved" }));
    assert!(abilities
        .iter()
        .all(|ability| ability["kind"] != "replacement"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn coverage_cli_rejects_an_unknown_set_before_writing_a_report() {
    use std::process::Command;

    let path = std::env::temp_dir().join(format!("unknown-set-{}.json", std::process::id()));
    let summary = path.with_extension("md");
    let output = Command::new(env!("CARGO_BIN_EXE_semantic_conformance"))
        .args([
            "coverage",
            "--sets",
            "lea,unknown",
            "--seed",
            "24301",
            "--max-commands",
            "1",
            "--report",
        ])
        .arg(&path)
        .arg("--summary-md")
        .arg(&summary)
        .arg("--failure-dir")
        .arg(path.with_extension("failures"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown set"));
    assert!(!path.exists());
    assert!(!summary.exists());
}
