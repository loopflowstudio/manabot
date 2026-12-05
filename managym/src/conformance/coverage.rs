use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

use serde::Serialize;

use super::{
    atomic_write_json,
    bounded::{remove_receipt, run_case, CaseHandoff},
    FailureReceipt, Start,
};
use crate::{
    cards::content_pack::{default_content_pack, DefinitionKind},
    flow::{
        ability_coverage::{AbilityCounts, AbilityKey, AbilityKind},
        state_edit::{CardDestination, GameStateEdit},
    },
    state::{
        card::{CardDefId, InsetSpell, StaticAbility},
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
}

fn inventory(scope: CoverageScope<'_>) -> Result<Vec<Definition>, String> {
    let pack = default_content_pack();
    let mut definitions = Vec::new();
    let mut available = BTreeSet::new();
    let (all, input, label) = match scope {
        CoverageScope::Sets(input) => (input == "all", input, "set"),
        CoverageScope::Cards(input) => (false, input, "card"),
    };
    let requested: BTreeSet<_> = input.split(',').collect();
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
        let printing = pack.definition(pack.card_of_face(id)).unwrap();
        let key = printing.key;
        let selection = match scope {
            CoverageScope::Cards(_) => key,
            CoverageScope::Sets(_) => key.split_once('.').map_or(key, |(set, _)| set),
        };
        if !key.is_empty() {
            available.insert(selection);
        }
        if all || (!key.is_empty() && requested.contains(selection)) {
            definitions.push(Definition {
                id,
                key: if key.is_empty() {
                    printing.registry_name()
                } else {
                    key
                },
                face,
                name: row.definition.registry_name(),
            });
        }
    }
    if !all {
        if let Some(unknown) = requested.difference(&available).next() {
            return Err(format!("unknown {label} {unknown:?}"));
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
    let lands = BASIC_LANDS.repeat(2);
    let player = deck(
        0,
        "card under test",
        target,
        &lands,
        &["Hill Giant", "Divination", "Unsummon"],
    );
    let opponent = deck(
        1,
        "opponent",
        "Giant Growth",
        &["Forest", "Gray Ogre", "Wall of Stone"],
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

fn card_row<'a>(
    definition: &'a Definition,
    counts: &BTreeMap<AbilityKey, AbilityCounts>,
) -> CardRow<'a> {
    let card = default_content_pack().definition(definition.id).unwrap();
    let mut abilities = Vec::new();
    let mut add = |kind, slots| {
        for printed_index in 0..slots {
            let count = counts
                .get(&AbilityKey(definition.id, kind, printed_index))
                .copied()
                .unwrap_or_default();
            let status = match kind {
                AbilityKind::Keyword => Status::Listed,
                AbilityKind::Static
                    if matches!(
                        card.statics[printed_index],
                        StaticAbility::EntersTapped { .. } | StaticAbility::Protection(_)
                    ) =>
                {
                    if count.applied > 0 {
                        Status::Applied
                    } else {
                        Status::NeverApplied
                    }
                }
                AbilityKind::Static if count.stacked == 0 => Status::Listed,
                AbilityKind::Replacement if count.applied > 0 => Status::Applied,
                AbilityKind::Replacement => Status::NeverApplied,
                _ if count.resolved > 0 => Status::Resolved,
                _ if count.stacked > 0 => Status::StackedNeverResolved,
                _ => Status::NeverReached,
            };
            abilities.push(AbilityRow {
                kind,
                printed_index,
                counts: (status != Status::Listed).then_some(count),
                status,
            });
        }
    };
    if !card.spell_effects.is_empty() || card.types.is_instant_or_sorcery() {
        add(AbilityKind::Spell, 1);
    }
    match &card.inset {
        Some(InsetSpell::Adventure(_)) => add(AbilityKind::Adventure, 1),
        Some(InsetSpell::Omen(_)) => add(AbilityKind::Omen, 1),
        Some(InsetSpell::Prepared(_)) => add(AbilityKind::Prepared, 1),
        _ => {}
    }
    add(AbilityKind::Activated, card.activated_abilities.len());
    add(AbilityKind::Triggered, card.abilities.len());
    add(AbilityKind::Mana, card.mana_abilities.len());
    add(
        AbilityKind::TriggeredMana,
        card.triggered_mana_abilities.len(),
    );
    add(AbilityKind::Replacement, card.replacement_effects.len());
    add(AbilityKind::Static, card.statics.len());
    add(AbilityKind::Keyword, card.keywords.iter().count());
    CardRow {
        definition: definition.key,
        face: definition.face,
        name: definition.name,
        abilities,
    }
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
    cards: Vec<CardRow<'a>>,
    never_reached: Vec<(AbilityKind, Misses<'a>)>,
    stacked_never_resolved: Vec<(AbilityKind, Misses<'a>)>,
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

pub fn coverage(
    scope: CoverageScope<'_>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &Path,
    failure_directory: &Path,
) -> Result<CoverageSummary, String> {
    if !(1..=2_000).contains(&max_commands) || case_timeout_ms == 0 {
        return Err(
            "coverage requires max_commands in 1..=2000 and a positive case timeout".into(),
        );
    }
    let definitions = inventory(scope)?;
    let began = Instant::now();
    let mut counts: BTreeMap<_, AbilityCounts> = BTreeMap::new();
    let mut failures: BTreeMap<String, (usize, PathBuf)> = BTreeMap::new();
    let mut cases = 0;
    let mut commands = 0;
    for definition in &definitions {
        if !matches!(definition.face, Face::Front) {
            continue;
        }
        let index = cases;
        cases += 1;
        let receipt = FailureReceipt::new(
            start_for(definition.name),
            seed,
            index,
            max_commands,
            case_timeout_ms,
            false,
        );
        let outcome = run_case(
            receipt,
            true,
            CaseHandoff::Run {
                directory: failure_directory,
                index,
            },
        );
        commands += outcome.commands;
        for (key, count) in outcome.counts {
            counts.entry(key).or_default().accumulate(count);
        }
        if let Some(receipt) = outcome.failure {
            let length = receipt.action_tape.len();
            if failures
                .get(&receipt.error)
                .is_none_or(|(previous, _)| length < *previous)
            {
                let path = receipt.persist(failure_directory, index)?;
                if let Some((_, previous)) = failures.insert(receipt.error, (length, path)) {
                    remove_receipt(&previous)?;
                }
            }
        }
    }
    let cards = definitions
        .iter()
        .map(|definition| card_row(definition, &counts))
        .collect::<Vec<_>>();
    let mut totals: BTreeMap<Status, usize> = BTreeMap::new();
    for ability in cards.iter().flat_map(|card| &card.abilities) {
        *totals.entry(ability.status).or_default() += 1;
    }
    let status = |key| totals.get(&key).copied().unwrap_or_default();
    let report = Report {
        schema_version: 1,
        content_digest: default_content_pack().content_digest(),
        seed,
        max_commands,
        case_timeout_ms,
        cases,
        commands,
        elapsed_ms: began.elapsed().as_millis(),
        never_reached: rank_misses(&cards, Status::NeverReached),
        stacked_never_resolved: rank_misses(&cards, Status::StackedNeverResolved),
        cards,
        failures: failures
            .iter()
            .map(|(error, (_, receipt))| Failure { error, receipt })
            .collect(),
    };
    atomic_write_json(report_path, &report)?;
    Ok(CoverageSummary {
        cases,
        commands,
        definitions: report.cards.len(),
        abilities: totals.values().sum(),
        resolved: status(Status::Resolved),
        stacked_never_resolved: status(Status::StackedNeverResolved),
        never_reached: status(Status::NeverReached),
        applied: status(Status::Applied),
        never_applied: status(Status::NeverApplied),
        failures: report.failures.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
