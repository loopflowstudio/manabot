use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

use super::{
    atomic_write_json,
    bounded::{case_clock, run_case, Case},
    FailureReceipt, Start,
};
use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind},
    cards::content_pack::{default_content_pack, DefinitionKind},
    flow::{
        ability_coverage::{
            has_spell_program, keyword_trigger_slots, AbilityCounts, AbilityKey, AbilityKind,
        },
        game::{ActivationSource, Game, PendingChoice},
        state_edit::{CardDestination, GameStateEdit},
        statics::Asker,
    },
    state::{
        ability::{Ability, AttackSize, DayNight, PaymentCost, TriggerCondition},
        card::{AbilityRating, ActivationZone, CardDefId, InsetSpell, Keyword, SpellProfile},
        game_object::{ObjectId, PlayerId, Target},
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
    let unknown = |name: &str| format!("unknown {label} {name:?} (expected {example})");
    let requested: BTreeSet<_> = input.split(',').map(str::trim).collect();
    let selected = match scope {
        CoverageScope::Cards(_) => requested.clone(),
        // A set is every card printed in it, reprints included.
        CoverageScope::Sets(_) if !all => {
            let mut printed = BTreeSet::new();
            for set in &requested {
                printed.extend(pack.cards_printed_in(set).ok_or_else(|| unknown(set))?);
            }
            printed
        }
        CoverageScope::Sets(_) => BTreeSet::new(),
    };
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
        if all || (!key.is_empty() && selected.contains(key)) {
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
        let found: BTreeSet<_> = definitions.iter().map(|row| row.key).collect();
        if let Some(missing) = requested.difference(&found).next() {
            return Err(unknown(missing));
        }
    }
    Ok(definitions)
}

const BASIC_LANDS: [&str; 5] = ["Plains", "Island", "Swamp", "Mountain", "Forest"];
const SUPPORT_SPELLS: [&str; 3] = ["Three Tree Mascot", "Aang's Journey", "Abandon Attachments"];

fn seat(
    edits: &mut Vec<GameStateEdit>,
    player: usize,
    label: &str,
    hand: &[&str],
    battlefield: &[&str],
    graveyard: &[&str],
) -> PlayerConfig {
    let mut cards = BASIC_LANDS
        .map(|land| (land.to_owned(), 12))
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let mut nonbasics = 0;
    for &name in hand.iter().chain(battlefield).chain(graveyard) {
        if !BASIC_LANDS.contains(&name) {
            *cards
                .get_mut(BASIC_LANDS[nonbasics % BASIC_LANDS.len()])
                .unwrap() -= 1;
            *cards.entry(name.into()).or_default() += 1;
            nonbasics += 1;
        }
    }
    edits.extend(hand.iter().map(|&name| GameStateEdit::MoveCard {
        player,
        name: name.into(),
        zone: None,
        to: CardDestination::Hand,
    }));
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
}

fn start_for(target: &str) -> Start {
    // A fixture copy would share the tested printing's counters. Keep the
    // tested spell distinct, especially when it is also an opponent spell.
    let support = |cards: &[&'static str]| {
        cards
            .iter()
            .copied()
            .filter(|&name| name != target || BASIC_LANDS.contains(&name))
            .collect::<Vec<_>>()
    };
    let mut edits = Vec::new();
    let mut battlefield = BASIC_LANDS.repeat(4);
    battlefield.extend(["Three Tree Mascot", "Chameleon Colossus"]);
    let mut hand = vec![target];
    hand.extend(support(&SUPPORT_SPELLS));
    let player = seat(
        &mut edits,
        0,
        "card under test",
        &hand,
        &support(&battlefield),
        &support(&[
            "Savannah Lions",
            "Hill Giant",
            "Three Tree Mascot",
            "Divination",
            "Unsummon",
        ]),
    );
    let opponent = seat(
        &mut edits,
        1,
        "opponent",
        &support(&[
            "Giant Growth",
            "Unsummon",
            "Lightning Bolt",
            "Savannah Lions",
            "Typhoid Rats",
        ]),
        &support(
            &[
                BASIC_LANDS.as_slice(),
                &[
                    "Azorius Guildgate",
                    "Gray Ogre",
                    "Savannah Lions",
                    "Wind Drake",
                    "Wall of Stone",
                    "Waterbending Scroll",
                    "Honor of the Pure",
                ],
            ]
            .concat(),
        ),
        &support(&["Savannah Lions", "Divination", "Unsummon"]),
    );
    edits.extend(["token.bear_2_2_g", "token.zombie_2_2_b"].map(|key| {
        GameStateEdit::CreateToken {
            key: key.into(),
            controller: 1,
            ready: true,
            tapped: false,
        }
    }));
    Start {
        decks: vec![player, opponent],
        edits,
    }
}

fn combat_trigger(condition: &TriggerCondition) -> bool {
    match condition {
        TriggerCondition::Attacks { .. }
        | TriggerCondition::Trains { .. }
        | TriggerCondition::BecomesBlocked { .. }
        | TriggerCondition::SourceDealsDamage
        | TriggerCondition::SourceDealsCombatDamage
        | TriggerCondition::DealsCombatDamage { .. }
        | TriggerCondition::DealsDamage { .. }
        | TriggerCondition::WhileSourceAttacking { .. } => true,
        TriggerCondition::AnyOf(conditions) => conditions.iter().any(combat_trigger),
        TriggerCondition::OnceEachTurn { condition } => combat_trigger(condition),
        _ => false,
    }
}

fn trigger_to_exercise(key: AbilityKey, matches: impl Fn(&TriggerCondition) -> bool) -> bool {
    let AbilityKey(face, kind, index) = key;
    let printed = default_content_pack().definition(face).unwrap();
    let reads_trigger = |ability: &Ability| matches!(ability, Ability::Triggered { condition, .. } if matches(condition));
    match kind {
        AbilityKind::Triggered => printed.abilities.get(index).is_some_and(reads_trigger),
        AbilityKind::Static => printed.statics[index]
            .keyword_triggers()
            .iter()
            .any(reads_trigger),
        _ => false,
    }
}

fn sacrifices_target(game: &Game, object: ObjectId) -> bool {
    fn matches_sacrifice(
        game: &Game,
        object: ObjectId,
        source: ObjectId,
        cost: &PaymentCost,
    ) -> bool {
        match cost {
            PaymentCost::Sacrifice(cost) => {
                game.object_matches_predicate(object, &cost.predicate, Asker::Source(source))
            }
            PaymentCost::All(costs) => costs
                .iter()
                .any(|cost| matches_sacrifice(game, object, source, cost)),
            _ => false,
        }
    }
    match &game.pending_choice {
        Some(PendingChoice::ActivatedTarget(activation)) => {
            let source = match activation.source {
                ActivationSource::Permanent(id) => game.permanent_object(id),
                ActivationSource::Card(id) => Some(game.state.object_of(id)),
            };
            source.is_some_and(|source| {
                (source == object && activation.ability.sacrifices_source())
                    || activation
                        .ability
                        .costs
                        .iter()
                        .any(|cost| matches_sacrifice(game, object, source, cost))
            })
        }
        Some(PendingChoice::ChooseTargets { targeting, .. }) => targeting
            .cast
            .spell(&game.state[targeting.object])
            .payment_costs()
            .any(|cost| matches_sacrifice(game, object, targeting.object, cost)),
        _ => false,
    }
}

fn choose(
    game: &Game,
    space: &ActionSpace,
    rng: &mut ChaCha8Rng,
    card: CardDefId,
    wanted: &BTreeSet<AbilityKey>,
) -> usize {
    let pack = default_content_pack();
    let coverage = game.ability_coverage.as_ref().expect("coverage game");
    let wants = |key| {
        wanted.contains(&key)
            && coverage
                .counts
                .get(&key)
                .is_none_or(|count| count.resolved == 0)
    };
    let is_card = |object: ObjectId| {
        let row = &game.state[object];
        row.owner == PlayerId(0)
            && (pack.card_of_face(row.definition_id) == card || row.retained_base().0 == card)
    };
    let active = || wanted.iter().copied().filter(|&key| wants(key));
    let player = space.player == Some(PlayerId(0));
    let priority = space.kind == ActionSpaceKind::Priority;
    // Passing lets the wanted program finish before another activation
    // buries it or removes its target.
    let waiting_for_stack = priority
        && player
        && game
            .state
            .stack_objects
            .iter()
            .any(|stack| coverage.stacked_key(stack).is_some_and(wants));
    let combat = matches!(
        space.kind,
        ActionSpaceKind::DeclareAttacker | ActionSpaceKind::DeclareBlocker
    ) && active().any(|key| trigger_to_exercise(key, combat_trigger));
    let training = combat
        && active().any(|key| {
            trigger_to_exercise(key, |condition| {
                matches!(
                    condition,
                    TriggerCondition::Trains { .. }
                        | TriggerCondition::Attacks {
                            attackers: AttackSize::WithGreaterPower,
                            ..
                        }
                )
            })
        });
    let own_board = if (priority && player) || combat {
        game.battlefield_permanents(PlayerId(0))
    } else {
        Vec::new()
    };
    let on_board = own_board.iter().find_map(|&permanent| {
        game.permanent_object(permanent)
            .filter(|&object| is_card(object))
            .map(|object| (permanent, object))
    });
    let large_board = priority
        && player
        && own_board
            .iter()
            .filter(|&&permanent| {
                game.permanent_object(permanent)
                    .is_some_and(|object| game.state[object].types.is_land())
            })
            .count()
            >= 10;
    let waiting_for_night = priority
        && player
        && game.state.turn.day_night == Some(DayNight::Day)
        && on_board.is_some_and(|(_, object)| {
            pack.back_face_row(card).is_some_and(|(back, face)| {
                game.state[object].definition_id != back
                    && face.keywords.iter().any(|key| key == Keyword::Nightbound)
                    && active().any(|key| key.0 == back)
            })
        });
    let wants_main_face = active().any(|AbilityKey(face, kind, index)| match kind {
        AbilityKind::Adventure | AbilityKind::Omen => false,
        AbilityKind::Activated => {
            pack.definition(face).unwrap().activated_abilities[index].zone
                == ActivationZone::Battlefield
        }
        _ => true,
    });
    let wants_bonus_mana = active().any(|key| key.1 == AbilityKind::TriggeredMana);
    let score = |action: &Action| {
        if (waiting_for_stack || waiting_for_night) && matches!(action, Action::PassPriority { .. })
        {
            return 9;
        }
        if player && game.coverage_offer_matches(action, wants) {
            let inset = matches!(
                action,
                Action::CastSpell {
                    profile: SpellProfile::Adventure | SpellProfile::Omen,
                    ..
                }
            );
            if !inset || !wants_main_face {
                return 8;
            }
        }
        match *action {
            Action::TapForMana { permanent, .. } if player && wants_bonus_mana => {
                let view = game.characteristics(permanent);
                i32::from(view.types.is_land() && view.types.is_creature()) * 3
            }
            Action::PlayLand { object, .. }
            | Action::CastSpell { object, .. }
            | Action::Foretell { object, .. }
            | Action::TurnFaceUp { object, .. }
                if player && is_card(object) =>
            {
                if matches!(
                    action,
                    Action::CastSpell {
                        profile: SpellProfile::Adventure | SpellProfile::Omen,
                        ..
                    }
                ) {
                    4
                } else {
                    6
                }
            }
            Action::CastSpell { object, .. }
                if player && SUPPORT_SPELLS.contains(&game.state[object].name.as_str()) =>
            {
                if on_board.is_some() {
                    3
                } else {
                    -1
                }
            }
            Action::CastSpell { .. } if !player => 3,
            Action::ActivateAbility { permanent, .. }
                if priority
                    && !player
                    && game
                        .permanent_object(permanent)
                        .is_some_and(|object| game.state[object].name == "Waterbending Scroll") =>
            {
                -1
            }
            Action::PlayLand { object, .. }
                if large_board && BASIC_LANDS.contains(&game.state[object].name.as_str()) =>
            {
                -1
            }
            Action::ChooseTarget {
                player,
                target: Target::Permanent(permanent),
            } => {
                let Some(object) = game.permanent_object(permanent) else {
                    return 0;
                };
                let controller = game.state.permanents[permanent]
                    .as_ref()
                    .unwrap()
                    .controller;
                if controller == player && sacrifices_target(game, object) {
                    -2
                } else if player != PlayerId(0) && is_card(object) {
                    3
                } else {
                    0
                }
            }
            Action::PayCost { .. } => 2,
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } if player && combat => {
                if let Some((tested, _)) = on_board {
                    if tested == permanent
                        || (training
                            && game.characteristics(permanent).power
                                > game.characteristics(tested).power)
                    {
                        return 3;
                    }
                }
                0
            }
            Action::DeclareBlocker {
                attacker: Some(attacker),
                ..
            } if !player && combat && on_board.is_some_and(|(tested, _)| tested == attacker) => -1,
            _ => 0,
        }
    };
    // Reservoir sampling keeps tie-breaking seeded without allocating per decision.
    let (mut best, mut selected, mut tied) = (i32::MIN, 0, 0);
    for (index, action) in space.actions.iter().enumerate() {
        let rank = score(action);
        if rank > best {
            (best, selected, tied) = (rank, index, 1);
        } else if rank == best {
            tied += 1;
            if rng.gen_range(0..tied) == 0 {
                selected = index;
            }
        }
    }
    selected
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
        let mut wanted = BTreeSet::new();
        let back = pack.back_face_row(id).map(|(back, row)| Definition {
            id: back,
            front: id,
            key,
            name: row.registry_name(),
            face: Face::Back,
        });
        for face in std::iter::once(definition).chain(back.as_ref()) {
            wanted.extend(
                card_row(face, &sweep.counts)?
                    .abilities
                    .into_iter()
                    .filter_map(|row| {
                        matches!(
                            row.status,
                            Status::NeverReached | Status::StackedNeverResolved
                        )
                        .then_some(AbilityKey(
                            face.id,
                            row.kind,
                            row.printed_index,
                        ))
                    }),
            );
        }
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
            |game, space, rng| Some(choose(game, space, rng, id, &wanted)),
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
    use super::super::bounded::{replay_failure_with, Execution, DEFAULT_CASE_TIMEOUT_MS};
    use super::*;
    use std::{
        sync::atomic::{AtomicU64, Ordering},
        time::Duration,
    };

    #[test]
    fn coverage_prefers_a_printed_mana_offer_and_counts_the_same_slot() {
        let id = default_content_pack().definition_id("Sol Ring").unwrap();
        let key = AbilityKey(id, AbilityKind::Mana, 0);
        let wanted = BTreeSet::from([key]);
        let mut saw_mana_choice = false;
        let outcome = run_case(
            Case::new(
                start_for("Sol Ring"),
                24301,
                0,
                48,
                DEFAULT_CASE_TIMEOUT_MS,
                false,
            ),
            None,
            |game, space, rng| {
                let index = choose(game, space, rng, id, &wanted);
                let is_wanted =
                    |action: &Action| game.coverage_offer_matches(action, |offer| offer == key);
                if !saw_mana_choice && space.actions.iter().any(is_wanted) {
                    assert!(space.actions.iter().any(|action| !is_wanted(action)));
                    assert!(matches!(space.actions[index], Action::TapForMana { .. }));
                    assert!(is_wanted(&space.actions[index]));
                    saw_mana_choice = true;
                }
                Some(index)
            },
            case_clock,
            |_, _| Err("unexpected timeout".into()),
            |_| {},
        );
        assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
        assert!(saw_mana_choice);
        let count = outcome.counts[&key];
        assert!(count.stacked > 0);
        assert_eq!(count.stacked, count.resolved);
    }

    #[test]
    fn coverage_lets_a_wanted_activation_resolve_before_activating_again() {
        let id = default_content_pack()
            .definition_id("Chimeric Staff")
            .unwrap();
        let key = AbilityKey(id, AbilityKind::Activated, 0);
        let wanted = BTreeSet::from([key]);
        let outcome = run_case(
            Case::new(
                start_for("Chimeric Staff"),
                24301,
                card_seed_key("usg.chimeric_staff"),
                128,
                DEFAULT_CASE_TIMEOUT_MS,
                false,
            ),
            None,
            |game, space, rng| Some(choose(game, space, rng, id, &wanted)),
            case_clock,
            |_, _| Err("unexpected timeout".into()),
            |_| {},
        );
        assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
        assert!(
            outcome.counts[&key].resolved > 0,
            "{:?}",
            outcome.counts[&key]
        );
    }

    #[test]
    fn coverage_receipts_replay_even_with_different_choices() {
        let id = default_content_pack()
            .definition_id("Lightning Bolt")
            .unwrap();
        let wanted = BTreeSet::from([AbilityKey(id, AbilityKind::Spell, 0)]);
        let case = Case::new(
            start_for("Lightning Bolt"),
            24301,
            0,
            1,
            DEFAULT_CASE_TIMEOUT_MS,
            false,
        );
        let fault = |_: &mut Execution| panic!("coverage replay control");
        let fail = |_: &FailureReceipt, _: Duration| Err("unexpected timeout".into());
        let recorded = run_case(
            case.clone(),
            None,
            |game, space, rng| Some(choose(game, space, rng, id, &wanted)),
            case_clock,
            fail,
            fault,
        )
        .failure
        .unwrap();
        let other = run_case(
            case,
            None,
            |_, space, _| {
                space
                    .actions
                    .iter()
                    .position(|action| matches!(action, Action::PassPriority { .. }))
            },
            case_clock,
            fail,
            fault,
        )
        .failure
        .unwrap();
        assert_ne!(recorded.action_tape, other.action_tape);
        assert!(
            replay_failure_with(Path::new("coverage.json"), &recorded, case_clock, fault)
                .unwrap()
                .contains("panic: coverage replay control")
        );
    }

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
        assert_eq!(keys(CoverageScope::Sets("fdn, vow")), standard);
        assert!(inventory(CoverageScope::Sets("zzz")).is_err());
        assert!(inventory(CoverageScope::Sets("fdn,")).is_err());
    }
}
