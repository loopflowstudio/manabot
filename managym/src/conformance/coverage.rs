use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

use serde::Serialize;

use super::{
    atomic_write_json,
    bounded::{case_clock, run_case, Case},
    FailureReceipt, Start,
};
use crate::{
    cards::content_pack::{default_content_pack, DefinitionKind},
    flow::{
        ability_coverage::{
            has_spell_program, keyword_trigger_slots, AbilityCounts, AbilityKey, AbilityKind,
        },
        state_edit::{CardDestination, GameStateEdit},
    },
    state::{
        card::{AbilityRating, CardDefId, InsetSpell},
        player::PlayerConfig,
    },
};

#[derive(Clone, Copy)]
pub enum CoverageScope<'a> {
    Sets(&'a str),
    Cards(&'a str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Face {
    Front,
    Back,
    Meld,
}

struct Definition {
    id: CardDefId,
    key: &'static str,
    face: Face,
    name: &'static str,
    front: CardDefId,
}

fn inventory(scope: CoverageScope<'_>) -> Result<Vec<Definition>, String> {
    let pack = default_content_pack();
    let mut definitions = Vec::new();
    let mut available = BTreeSet::new();
    let (all, input, label, example) = match scope {
        CoverageScope::Sets(input) => (
            input == "all",
            input,
            "set",
            "lowercase set codes such as jou",
        ),
        CoverageScope::Cards(input) => (
            false,
            input,
            "card",
            "catalog keys such as lea.lightning_bolt",
        ),
    };
    let requested: BTreeSet<_> = input.split(',').collect();
    // A set is every card printed in it, reprints included.
    let mut printed = BTreeSet::new();
    if let CoverageScope::Sets(_) = scope {
        if !all {
            for set in &requested {
                let cards = pack
                    .cards_printed_in(set)
                    .ok_or_else(|| format!("unknown {label} {set:?} (expected {example})"))?;
                printed.extend(cards.iter().copied());
            }
        }
    }
    for (id, row) in pack.rows() {
        let face = match row.kind {
            DefinitionKind::Card => Face::Front,
            DefinitionKind::BackFace => Face::Back,
            DefinitionKind::MeldResult => Face::Meld,
            _ => continue,
        };
        if row.fixture {
            continue;
        }
        let front = pack.card_of_face(id);
        let printing = pack.definition(front).unwrap();
        let key = printing.key;
        let selected = match scope {
            CoverageScope::Cards(_) => {
                if !key.is_empty() {
                    available.insert(key);
                }
                requested.contains(key)
            }
            CoverageScope::Sets(_) => printed.contains(key),
        };
        if all || (!key.is_empty() && selected) {
            definitions.push(Definition {
                id,
                key: if key.is_empty() {
                    printing.registry_name()
                } else {
                    key
                },
                face,
                front,
                name: row.definition.registry_name(),
            });
        }
    }
    if let CoverageScope::Cards(_) = scope {
        if let Some(unknown) = requested.difference(&available).next() {
            return Err(format!("unknown {label} {unknown:?} (expected {example})"));
        }
    }
    Ok(definitions)
}

fn start_for(target: &str) -> Start {
    const BASIC_LANDS: [&str; 5] = ["Plains", "Island", "Swamp", "Mountain", "Forest"];
    let mut edits = Vec::new();
    let mut deck = |player, label, hand: &str, battlefield: &[&str], graveyard: &[&str]| {
        let mut cards = BASIC_LANDS
            .into_iter()
            .map(|land| (land.to_owned(), 12))
            .collect::<BTreeMap<_, _>>();
        for name in [hand]
            .into_iter()
            .chain(battlefield.iter().chain(graveyard).copied())
        {
            if !BASIC_LANDS.contains(&name) {
                *cards.get_mut("Plains").unwrap() -= 1;
                *cards.entry(name.into()).or_default() += 1;
            }
        }
        edits.push(GameStateEdit::MoveCard {
            player,
            name: hand.into(),
            zone: None,
            to: CardDestination::Hand,
        });
        edits.extend(
            battlefield
                .iter()
                .map(|&name| GameStateEdit::MoveToBattlefield {
                    player,
                    name: name.into(),
                    zone: None,
                    controller: None,
                    ready: true,
                    tapped: false,
                    attached_to: None,
                }),
        );
        edits.extend(graveyard.iter().map(|&name| GameStateEdit::MoveCard {
            player,
            name: name.into(),
            zone: None,
            to: CardDestination::Graveyard,
        }));
        PlayerConfig::new(label, cards).submit_to_world()
    };
    // A ready Hill Giant gives the card under test a creature to equip,
    // sacrifice, tap or attack beside. The opponent's Waterbending Scroll and
    // Honor of the Pure are an artifact and an enchantment to target; they
    // barely act, since the Scroll only draws and Honor pumps only white
    // creatures.
    let mut battlefield = BASIC_LANDS.repeat(2);
    battlefield.push("Hill Giant");
    let player = deck(
        0,
        "card under test",
        target,
        &battlefield,
        &["Hill Giant", "Divination", "Unsummon"],
    );
    let opponent = deck(
        1,
        "opponent",
        "Giant Growth",
        &[
            "Forest",
            "Gray Ogre",
            "Wall of Stone",
            "Waterbending Scroll",
            "Honor of the Pure",
        ],
        &["Savannah Lions", "Divination", "Unsummon"],
    );
    Start {
        decks: vec![player, opponent],
        edits,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Resolved,
    StackedNeverResolved,
    NeverReached,
    Applied,
    NeverApplied,
    Listed,
}

#[derive(Serialize)]
struct AbilityRow {
    kind: AbilityKind,
    printed_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    counts: Option<AbilityCounts>,
    status: Status,
}

#[derive(Serialize)]
struct CardRow<'a> {
    definition: &'a str,
    face: Face,
    name: &'a str,
    abilities: Vec<AbilityRow>,
}

fn definition_counts(
    counts: &BTreeMap<AbilityKey, AbilityCounts>,
    id: CardDefId,
) -> impl Iterator<Item = (&AbilityKey, &AbilityCounts)> {
    counts.range(
        AbilityKey(id, AbilityKind::Spell, 0)..=AbilityKey(id, AbilityKind::Keyword, usize::MAX),
    )
}

fn card_row<'a>(
    definition: &'a Definition,
    counts: &BTreeMap<AbilityKey, AbilityCounts>,
) -> Result<CardRow<'a>, String> {
    let card = default_content_pack().definition(definition.id).unwrap();
    let mut abilities = Vec::new();
    let mut add = |kind, slots, rating: &dyn Fn(usize) -> AbilityRating| {
        for printed_index in 0..slots {
            let count = counts
                .get(&AbilityKey(definition.id, kind, printed_index))
                .copied()
                .unwrap_or_default();
            let status = match rating(printed_index) {
                AbilityRating::Listed => Status::Listed,
                AbilityRating::Application if count.applied > 0 => Status::Applied,
                AbilityRating::Application => Status::NeverApplied,
                AbilityRating::Resolution if count.resolved > 0 => Status::Resolved,
                AbilityRating::Resolution if count.stacked > 0 => Status::StackedNeverResolved,
                AbilityRating::Resolution => Status::NeverReached,
            };
            abilities.push(AbilityRow {
                kind,
                printed_index,
                counts: (status != Status::Listed).then_some(count),
                status,
            });
        }
    };
    let resolution = |_| AbilityRating::Resolution;
    if has_spell_program(card) {
        add(AbilityKind::Spell, 1, &resolution);
    }
    match &card.inset {
        Some(InsetSpell::Adventure(_)) => add(AbilityKind::Adventure, 1, &resolution),
        Some(InsetSpell::Omen(_)) => add(AbilityKind::Omen, 1, &resolution),
        Some(InsetSpell::Prepared(_)) => add(AbilityKind::Prepared, 1, &resolution),
        _ => {}
    }
    add(
        AbilityKind::Activated,
        card.activated_abilities.len(),
        &resolution,
    );
    add(
        AbilityKind::Triggered,
        card.abilities.len() - keyword_trigger_slots(card).count(),
        &resolution,
    );
    add(AbilityKind::Mana, card.mana_abilities.len(), &resolution);
    add(
        AbilityKind::TriggeredMana,
        card.triggered_mana_abilities.len(),
        &resolution,
    );
    add(
        AbilityKind::Replacement,
        card.replacement_effects.len(),
        &|_| AbilityRating::Application,
    );
    add(AbilityKind::Static, card.statics.len(), &|index| {
        card.statics[index].coverage_rating()
    });
    add(AbilityKind::Keyword, card.keywords.iter().count(), &|_| {
        AbilityRating::Listed
    });
    if let Some((AbilityKey(_, kind, index), _)) =
        definition_counts(counts, definition.id).find(|(AbilityKey(_, kind, index), _)| {
            !abilities
                .iter()
                .any(|row| row.kind == *kind && row.printed_index == *index && row.counts.is_some())
        })
    {
        return Err(format!(
            "coverage count has no rated printed row: ({}, {:?}, {kind:?}, {index})",
            definition.key, definition.face
        ));
    }
    Ok(CardRow {
        definition: definition.key,
        face: definition.face,
        name: definition.name,
        abilities,
    })
}

#[derive(Default, Serialize)]
struct Misses<'a> {
    count: usize,
    sample_cards: Vec<&'a str>,
}

fn rank_misses<'a>(cards: &[CardRow<'a>], status: Status) -> Vec<(AbilityKind, Misses<'a>)> {
    let mut misses: BTreeMap<_, Misses<'_>> = BTreeMap::new();
    for card in cards {
        for ability in card
            .abilities
            .iter()
            .filter(|ability| ability.status == status)
        {
            let entry = misses.entry(ability.kind).or_default();
            entry.count += 1;
            if entry.sample_cards.len() < 5 && !entry.sample_cards.contains(&card.name) {
                entry.sample_cards.push(card.name);
            }
        }
    }
    let mut ranked = misses.into_iter().collect::<Vec<_>>();
    ranked.sort_by_key(|(kind, misses)| (std::cmp::Reverse(misses.count), *kind));
    ranked
}

#[derive(Serialize)]
struct Failure<'a> {
    error: &'a str,
    receipt: &'a Path,
}

#[derive(Serialize)]
struct Report<'a> {
    schema_version: u32,
    content_digest: String,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    cases: usize,
    commands: usize,
    elapsed_ms: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    stopped_at: Option<&'a str>,
    not_run: Vec<&'a str>,
    totals: BTreeMap<AbilityKind, BTreeMap<Status, usize>>,
    cards: Vec<CardRow<'a>>,
    never_reached_by_kind: Vec<(AbilityKind, Misses<'a>)>,
    stacked_never_resolved_by_kind: Vec<(AbilityKind, Misses<'a>)>,
    failures: Vec<Failure<'a>>,
}

#[derive(Debug)]
pub struct CoverageSummary {
    pub cases: usize,
    pub commands: usize,
    pub definitions: usize,
    pub abilities: usize,
    pub resolved: usize,
    pub stacked_never_resolved: usize,
    pub never_reached: usize,
    pub applied: usize,
    pub never_applied: usize,
    pub failures: usize,
}

impl std::fmt::Display for CoverageSummary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "coverage: {} definitions, {} abilities (resolved {}/{} rated, {} stacked_never_resolved, {} never_reached; {} applied, {} never_applied), {} failures",
            self.definitions,
            self.abilities,
            self.resolved,
            self.resolved + self.stacked_never_resolved + self.never_reached,
            self.stacked_never_resolved,
            self.never_reached,
            self.applied,
            self.never_applied,
            self.failures,
        )
    }
}

struct Sweep<'a> {
    definitions: Vec<Definition>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &'a Path,
    failure_directory: &'a Path,
    began: Instant,
    counts: BTreeMap<AbilityKey, AbilityCounts>,
    failures: BTreeMap<String, (usize, PathBuf)>,
    completed: BTreeSet<CardDefId>,
    commands: usize,
}

impl Sweep<'_> {
    fn retain_failure(&mut self, receipt: FailureReceipt, label: &str) -> Result<(), String> {
        let length = receipt.action_tape.len();
        if self
            .failures
            .get(&receipt.error)
            .is_none_or(|(previous, _)| length < *previous)
        {
            let path = receipt.persist(self.failure_directory, label)?;
            if let Some((_, previous)) = self.failures.insert(receipt.error, (length, path)) {
                std::fs::remove_file(&previous)
                    .map_err(|error| format!("{}: {error}", previous.display()))?;
            }
        }
        Ok(())
    }

    fn write_report(
        &self,
        stopped: Option<(&str, &FailureReceipt)>,
    ) -> Result<CoverageSummary, String> {
        let timeout_receipt = stopped
            .map(|(key, receipt)| receipt.persist(self.failure_directory, key))
            .transpose();
        let stopped_at = stopped.map(|(key, _)| key);
        let not_run = stopped_at.map_or_else(Vec::new, |key| {
            self.definitions
                .iter()
                .filter(|definition| definition.face == Face::Front)
                .skip_while(|definition| definition.key != key)
                .skip(1)
                .map(|definition| definition.key)
                .collect()
        });
        let cards = self
            .definitions
            .iter()
            .filter(|definition| {
                stopped.is_none()
                    || self.completed.contains(&definition.front)
                    || (definition.face == Face::Meld
                        && definition_counts(&self.counts, definition.id)
                            .next()
                            .is_some())
            })
            .map(|definition| card_row(definition, &self.counts))
            .collect::<Result<Vec<_>, _>>()?;
        let mut totals: BTreeMap<_, BTreeMap<_, usize>> = BTreeMap::new();
        for ability in cards.iter().flat_map(|card| &card.abilities) {
            *totals
                .entry(ability.kind)
                .or_default()
                .entry(ability.status)
                .or_default() += 1;
        }
        let status = |key| totals.values().filter_map(|row| row.get(&key)).sum();
        let mut summary = CoverageSummary {
            cases: self.completed.len(),
            commands: self.commands,
            definitions: cards.len(),
            abilities: totals.values().flat_map(|row| row.values()).sum(),
            resolved: status(Status::Resolved),
            stacked_never_resolved: status(Status::StackedNeverResolved),
            never_reached: status(Status::NeverReached),
            applied: status(Status::Applied),
            never_applied: status(Status::NeverApplied),
            failures: self.failures.len(),
        };
        let mut failures = self
            .failures
            .iter()
            .map(|(error, (_, receipt))| Failure { error, receipt })
            .collect::<Vec<_>>();
        if let (Some((_, receipt)), Ok(Some(path))) = (stopped, &timeout_receipt) {
            failures.push(Failure {
                error: &receipt.error,
                receipt: path,
            });
            summary.failures += 1;
        }
        let report = Report {
            schema_version: 2,
            content_digest: default_content_pack().content_digest(),
            seed: self.seed,
            max_commands: self.max_commands,
            case_timeout_ms: self.case_timeout_ms,
            cases: summary.cases,
            commands: summary.commands,
            elapsed_ms: self.began.elapsed().as_millis(),
            stopped_at,
            not_run,
            totals,
            never_reached_by_kind: rank_misses(&cards, Status::NeverReached),
            stacked_never_resolved_by_kind: rank_misses(&cards, Status::StackedNeverResolved),
            cards,
            failures,
        };
        atomic_write_json(self.report_path, &report)?;
        if let Some((_, receipt)) = stopped {
            let path = timeout_receipt?.expect("a timeout writes a receipt");
            println!("{summary}");
            return Err(format!(
                "{}; replay {}; partial report {}",
                receipt.error,
                path.display(),
                self.report_path.display()
            ));
        }
        Ok(summary)
    }
}

fn card_seed_key(key: &str) -> u64 {
    // FNV-1a with fixed constants so scope, process and platform cannot change a case.
    key.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

pub fn coverage(
    scope: CoverageScope<'_>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &Path,
    failure_directory: &Path,
) -> Result<CoverageSummary, String> {
    coverage_with(
        scope,
        seed,
        max_commands,
        case_timeout_ms,
        report_path,
        failure_directory,
        case_clock,
        || {},
    )
}

fn coverage_with(
    scope: CoverageScope<'_>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &Path,
    failure_directory: &Path,
    clock: impl Fn() -> std::time::Duration + Sync,
    mut after_step: impl FnMut(),
) -> Result<CoverageSummary, String> {
    if !(1..=2_000).contains(&max_commands) || case_timeout_ms == 0 {
        return Err(
            "coverage requires max_commands in 1..=2000 and a positive case timeout".into(),
        );
    }
    let mut sweep = Sweep {
        definitions: inventory(scope)?,
        seed,
        max_commands,
        case_timeout_ms,
        report_path,
        failure_directory,
        began: Instant::now(),
        counts: BTreeMap::new(),
        failures: BTreeMap::new(),
        completed: BTreeSet::new(),
        commands: 0,
    };
    let pack = default_content_pack();
    for index in 0..sweep.definitions.len() {
        let definition = &sweep.definitions[index];
        if definition.face != Face::Front {
            continue;
        }
        let (id, key) = (definition.id, definition.key);
        let case = Case::new(
            start_for(definition.name),
            seed,
            card_seed_key(key),
            max_commands,
            case_timeout_ms,
            false,
        );
        let outcome = run_case(
            case,
            None,
            &clock,
            |receipt, _| {
                sweep
                    .write_report(Some((key, receipt)))
                    .map(|_| String::new())
            },
            |_| after_step(),
        );
        sweep.completed.insert(id);
        sweep.commands += outcome.commands;
        for (ability, count) in outcome.counts {
            // A fixture card can act in other cards' games. Its own row must
            // read the same in every scope. Meld results have no game of their own.
            if pack.card_of_face(ability.0) == id
                || pack
                    .row(ability.0)
                    .is_some_and(|row| row.kind == DefinitionKind::MeldResult)
            {
                sweep.counts.entry(ability).or_default().accumulate(count);
            }
        }
        if let Some(receipt) = outcome.failure {
            sweep.retain_failure(receipt, key)?;
        }
    }
    sweep.write_report(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicU64, Ordering},
        time::Duration,
    };

    #[test]
    fn unused_granting_static_is_never_reached() {
        let inventory = inventory(CoverageScope::Cards("roe.splinter_twin")).unwrap();
        let row = card_row(&inventory[0], &BTreeMap::new()).unwrap();
        assert!(row.abilities.iter().any(|ability| {
            ability.kind == AbilityKind::Static && ability.status == Status::NeverReached
        }));
    }

    #[test]
    fn coverage_rejects_a_count_without_a_printed_ability() {
        let inventory = inventory(CoverageScope::Cards("jou.banishing_light")).unwrap();
        let definition = &inventory[0];
        let counts = BTreeMap::from([(
            AbilityKey(definition.id, AbilityKind::Triggered, 100),
            AbilityCounts::default(),
        )]);
        let error = card_row(definition, &counts).err().unwrap();
        assert!(
            error.contains("(jou.banishing_light, Front, Triggered, 100)"),
            "{error}"
        );
    }

    #[test]
    fn coverage_watchdog_child() {
        let Some(root) = std::env::var_os("MANAGYM_COVERAGE_WATCHDOG_DIR").map(PathBuf::from)
        else {
            return;
        };
        let mut steps = 0;
        let cpu_ms = AtomicU64::new(0);
        coverage_with(
            CoverageScope::Cards(
                "jou.banishing_light,jou.dictate_of_kruphix,jou.temple_of_epiphany",
            ),
            24301,
            1,
            1_000,
            &root.join("coverage.json"),
            &root.join("failures"),
            || Duration::from_millis(cpu_ms.load(Ordering::Relaxed)),
            || {
                steps += 1;
                if steps == 2 {
                    cpu_ms.store(1_500, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_secs(4));
                    panic!("watchdog did not terminate coverage");
                }
            },
        )
        .unwrap();
        panic!("watchdog did not terminate coverage");
    }

    #[test]
    fn coverage_watchdog_writes_completed_cases_and_the_stopped_card() {
        use serde_json::Value;
        use std::{fs, process::Command};

        let root = std::env::temp_dir().join(format!("coverage-timeout-{}", std::process::id()));
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "conformance::coverage::tests::coverage_watchdog_child",
                "--nocapture",
            ])
            .env("MANAGYM_COVERAGE_WATCHDOG_DIR", &root)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("timeout: step exceeded 1000 ms"));
        assert!(
            String::from_utf8_lossy(&output.stdout).contains(
                "coverage: 1 definitions, 1 abilities (resolved 0/1 rated, 0 stacked_never_resolved, 1 never_reached; 0 applied, 0 never_applied), 1 failures"
            ),
            "{output:?}"
        );
        let report: Value = super::super::load_json(&root.join("coverage.json")).unwrap();
        assert_eq!(report["cases"], 1);
        assert_eq!(report["commands"], 1);
        assert_eq!(report["cards"][0]["definition"], "jou.banishing_light");
        assert_eq!(report["cards"].as_array().unwrap().len(), 1);
        assert_eq!(report["stopped_at"], "jou.dictate_of_kruphix");
        assert_eq!(
            report["not_run"],
            serde_json::json!(["jou.temple_of_epiphany"])
        );
        let path = Path::new(report["failures"][0]["receipt"].as_str().unwrap());
        assert!(path
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("jou.dictate_of_kruphix-game-"));
        let receipt: FailureReceipt = super::super::load_json(path).unwrap();
        assert_eq!(receipt.action_tape.len(), 1);
        assert_eq!(
            receipt.error,
            report["failures"][0]["error"].as_str().unwrap()
        );
        assert!(receipt.last_matching_checkpoint.is_some());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn full_catalog_inventory_distinguishes_keyless_meld_results() {
        let rows = inventory(CoverageScope::Sets("all")).unwrap();
        let identities = rows
            .iter()
            .map(|row| (row.key, row.face))
            .collect::<BTreeSet<_>>();
        assert_eq!(identities.len(), rows.len());
        for row in rows.iter().filter(|row| row.face == Face::Meld) {
            assert!(!row.key.is_empty());
        }
        assert!(inventory(CoverageScope::Cards("lea.lightning_bolt,")).is_err());
    }

    #[test]
    fn a_set_selects_its_reprints() {
        let keys = |scope| {
            inventory(scope)
                .unwrap()
                .into_iter()
                .map(|row| row.key)
                .collect::<BTreeSet<_>>()
        };
        let fdn = keys(CoverageScope::Sets("fdn"));
        assert!(fdn.contains("m13.krenko_mob_boss"));
        assert!(fdn.iter().any(|key| key.starts_with("fdn.")));
        let standard = keys(CoverageScope::Sets("fdn,vow"));
        assert!(standard.is_superset(&fdn));
        assert!(inventory(CoverageScope::Sets("zzz")).is_err());
        assert!(inventory(CoverageScope::Sets("fdn,")).is_err());
    }
}
