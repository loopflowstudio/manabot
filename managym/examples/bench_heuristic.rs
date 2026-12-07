//! Four-leg native heuristic deals on verified trophy pools. Each adjacent
//! pair keeps the decks and seed fixed and swaps the policies; the second
//! pair reverses the decks. Run from the checkout root:
//! `cargo run --manifest-path managym/Cargo.toml --release --example bench_heuristic -- --split train --deals 4 --sets tla,fdn --levers reply_losses`.
//! Omit `--levers` for an all-off mirror.

use managym::{
    agent::{
        action::{ActionSpaceKind, ActionType},
        env::Env,
        heuristic::{Heuristic, Levers},
        observation::Observation,
    },
    flow::turn::StepKind,
    state::player::{DecklistDisclosure, GameSetup, PlayerConfig},
    world::unsupported_cards,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    io::ErrorKind,
    path::Path,
    process::ExitCode,
    time::Instant,
};

const MAX_ACTIONS: usize = 64;
const MAX_DECISIONS: usize = 10_000;
const USAGE: &str =
    "usage: bench_heuristic --split train|held_out --deals N [--sets tla,fdn] [--levers name,...]";

type LeverField = fn(&mut Levers) -> &mut bool;
const LEVERS: &[(&str, LeverField)] = &[
    ("reply_losses", |l| &mut l.reply_losses),
    ("attack_ties", |l| &mut l.attack_ties),
    ("wide_search", |l| &mut l.wide_search),
    ("combat_triggers", |l| &mut l.combat_triggers),
    ("trick_timing", |l| &mut l.trick_timing),
    ("removal_timing", |l| &mut l.removal_timing),
    ("own_end_step", |l| &mut l.own_end_step),
    ("sweeper_patience", |l| &mut l.sweeper_patience),
    ("flash_ambush", |l| &mut l.flash_ambush),
    ("open_mana", |l| &mut l.open_mana),
    ("doomed_sacrifice", |l| &mut l.doomed_sacrifice),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Split {
    Train,
    HeldOut,
}

impl Split {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::HeldOut => "held_out",
        }
    }
}

#[derive(Clone, Copy)]
enum Set {
    Tla,
    Fdn,
}

impl Set {
    fn name(self) -> &'static str {
        match self {
            Self::Tla => "tla",
            Self::Fdn => "fdn",
        }
    }

    fn corpus_path(self) -> &'static str {
        match self {
            Self::Tla => "experiments/data/mtg409/pools-v2/corpus.json",
            Self::Fdn => "experiments/data/mtg540/pools-v1/corpus.json",
        }
    }

    fn seed(self, split: Split) -> u64 {
        match (self, split) {
            (Self::Tla, Split::Train) => 5_532_001,
            (Self::Tla, Split::HeldOut) => 5_532_002,
            (Self::Fdn, Split::Train) => 5_532_003,
            (Self::Fdn, Split::HeldOut) => 5_532_004,
        }
    }
}

struct Args {
    split: Split,
    deals: usize,
    sets: Vec<Set>,
    levers: Levers,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let (mut split, mut deals, mut sets, mut levers) = (None, None, None, None);
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--split" if split.is_none() => {
                    split = Some(match value.as_str() {
                        "train" => Split::Train,
                        "held_out" => Split::HeldOut,
                        _ => return Err(format!("unknown split {value}").into()),
                    });
                }
                "--deals" if deals.is_none() => {
                    deals = Some(value.parse::<std::num::NonZeroUsize>()?.get());
                }
                "--sets" if sets.is_none() => {
                    sets = Some(match value.as_str() {
                        "tla" => vec![Set::Tla],
                        "fdn" => vec![Set::Fdn],
                        "tla,fdn" | "fdn,tla" => vec![Set::Tla, Set::Fdn],
                        _ => return Err(format!("unknown set selection {value}").into()),
                    });
                }
                "--levers" if levers.is_none() => {
                    let mut selected = Levers::default();
                    for name in value.split(',') {
                        let (_, field) = LEVERS
                            .iter()
                            .find(|&&(key, _)| key == name)
                            .ok_or_else(|| format!("unknown lever {name:?}"))?;
                        if std::mem::replace(field(&mut selected), true) {
                            return Err(format!("duplicate lever {name}").into());
                        }
                    }
                    levers = Some(selected);
                }
                _ => return Err(format!("unexpected argument {flag}").into()),
            }
        }
        Ok(Self {
            split: split.ok_or("missing --split")?,
            deals: deals.ok_or("missing --deals")?,
            sets: sets.unwrap_or_else(|| vec![Set::Tla, Set::Fdn]),
            levers: levers.unwrap_or_default(),
        })
    }
}

#[derive(Deserialize)]
struct Manifest {
    files: BTreeMap<String, Artifact>,
}

#[derive(Deserialize)]
struct Artifact {
    sha256: String,
}

#[derive(Deserialize)]
struct Pool {
    id: String,
    split: Split,
    cards: BTreeMap<String, usize>,
    human_build: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
struct Corpus {
    pools: Vec<Pool>,
}

fn playable_decks(
    root: &Path,
    path: &str,
    artifact: &Artifact,
    split: Split,
) -> Result<Vec<PlayerConfig>, Box<dyn Error>> {
    let data = match fs::read(root.join(path)) {
        Ok(data) => data,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Err(format!(
                "missing {path}; fetch it with `uv run --extra artifacts python -m manabot.data fetch {path}`"
            ).into());
        }
        Err(error) => return Err(format!("cannot read {path}: {error}").into()),
    };
    if format!("{:x}", Sha256::digest(&data)) != artifact.sha256 {
        return Err(format!("{path} differs from experiments/data.manifest.json").into());
    }
    let corpus: Corpus = serde_json::from_slice(&data)?;
    let names: BTreeSet<_> = corpus
        .pools
        .iter()
        .filter(|p| p.split == split)
        .flat_map(|p| {
            p.cards
                .keys()
                .chain(p.human_build.keys())
                .map(String::as_str)
        })
        .collect();
    let unsupported: BTreeSet<_> = unsupported_cards(names).into_iter().collect();
    let decks: Vec<_> = corpus
        .pools
        .into_iter()
        .filter(|p| p.split == split)
        .filter(|p| {
            p.cards
                .keys()
                .chain(p.human_build.keys())
                .all(|name| !unsupported.contains(name))
        })
        .map(|p| {
            let sideboard = p
                .cards
                .into_iter()
                .filter_map(|(name, copies)| {
                    let left =
                        copies.saturating_sub(p.human_build.get(&name).copied().unwrap_or(0));
                    (left > 0).then_some((name, left))
                })
                .collect();
            PlayerConfig::new(p.id, p.human_build)
                .with_sideboard(sideboard)
                .submit_to_world()
        })
        .collect();
    if decks.len() < 2 {
        return Err(format!("{path} has fewer than two playable {} pools", split.name()).into());
    }
    Ok(decks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Leg {
    decks: [usize; 2],
    candidate: usize,
}

const LEGS: [Leg; 4] = [
    Leg {
        decks: [0, 1],
        candidate: 0,
    },
    Leg {
        decks: [0, 1],
        candidate: 1,
    },
    Leg {
        decks: [1, 0],
        candidate: 0,
    },
    Leg {
        decks: [1, 0],
        candidate: 1,
    },
];

#[derive(Default)]
struct Play {
    attack_offers: u64,
    attack_yes: u64,
    attackers: u64,
    chumps: u64,
    casts: u64,
    own_main_casts: u64,
    off_turn_casts: u64,
    casts_at_or_after_blocks: u64,
    held_instants: u64,
    held_instants_cast: u64,
    decision_ns: Vec<u64>,
}

impl Play {
    fn choice(&mut self, obs: &Observation, index: usize, ns: u64) {
        self.decision_ns.push(ns);
        let offer = &obs.action_space.actions[index];
        if obs.action_space.action_space_type == ActionSpaceKind::DeclareAttacker
            && obs.action_space.actions.len() >= 2
        {
            self.attack_offers += 1;
            self.attack_yes += u64::from(offer.declared == Some(true));
        }
        if offer.action_type == ActionType::PriorityCastSpell {
            self.casts += 1;
            self.off_turn_casts += u64::from(!obs.agent.is_active);
            self.own_main_casts += u64::from(
                obs.agent.is_active
                    && matches!(obs.turn.step, StepKind::Main | StepKind::PostcombatMain),
            );
            self.casts_at_or_after_blocks += u64::from(matches!(
                obs.turn.step,
                StepKind::DeclareBlockers
                    | StepKind::FirstStrikeCombatDamage
                    | StepKind::CombatDamage
            ));
        }
    }

    fn summary(mut self) -> Value {
        let rate = |num, den| (den != 0).then(|| num as f64 / den as f64);
        self.decision_ns.sort_unstable();
        let count = self.decision_ns.len();
        json!({
            "decisions": count,
            "latency_us": {
                "mean": (count != 0).then(|| self.decision_ns.iter().sum::<u64>() as f64 / count as f64 / 1000.0),
                "p99": (count != 0).then(|| self.decision_ns[(count * 99).div_ceil(100) - 1] as f64 / 1000.0),
                "max": self.decision_ns.last().map(|&ns| ns as f64 / 1000.0),
            },
            "attack_rate": rate(self.attack_yes, self.attack_offers),
            "attackers_offered": self.attack_offers,
            "attackers_declared": self.attack_yes,
            "chump_attack_rate": rate(self.chumps, self.attackers),
            "attackers_committed": self.attackers,
            "attackers_lost_for_nothing": self.chumps,
            "casts": {
                "all": self.casts,
                "own_main": self.own_main_casts,
                "off_turn": self.off_turn_casts,
                "combat_at_or_after_blocks": self.casts_at_or_after_blocks,
            },
            "main_phase_holds": {
                "instants": self.held_instants,
                "cast_before_next_own_untap": self.held_instants_cast,
                "rate": rate(self.held_instants_cast, self.held_instants),
            },
        })
    }
}

fn probe_holds(
    pending: &mut [BTreeMap<(i32, u8), u32>; 2],
    metrics: &mut Play,
    obs: &Observation,
    action: usize,
) {
    // No priority in untap. Expire this player's holds at the first
    // observation of their next turn, even if the other player is choosing.
    let seat = obs.agent.player_index as usize;
    let active = seat ^ usize::from(obs.turn.active_player_id != obs.agent.id);
    let turn = obs.turn.turn_number;
    pending[active].retain(|_, held_at| *held_at == turn);
    let chosen = &obs.action_space.actions[action];
    match chosen.action_type {
        ActionType::PriorityPassPriority => {
            for key in Heuristic::main_phase_instants(obs, MAX_ACTIONS) {
                if let std::collections::btree_map::Entry::Vacant(entry) = pending[seat].entry(key)
                {
                    entry.insert(turn);
                    metrics.held_instants += 1;
                }
            }
        }
        ActionType::PriorityCastSpell => {
            if let Some(&id) = chosen.focus.first() {
                metrics.held_instants_cast +=
                    u64::from(pending[seat].remove(&(id, chosen.spell_profile)).is_some());
            }
        }
        _ => {}
    }
}

#[derive(Deserialize)]
struct CardCapture {
    capture: Capture,
}

#[derive(Deserialize)]
struct Capture {
    exposure: CombatCounts,
}

#[derive(Deserialize)]
struct CombatCounts {
    attackers_committed: [u64; 2],
    attackers_lost_for_nothing: [u64; 2],
}

fn play_leg(
    seed: u64,
    pair: [&PlayerConfig; 2],
    leg: Leg,
    mut selectors: [Heuristic; 2],
    metrics: &mut [Play; 2],
    digest: &mut blake3::Hasher,
) -> Result<Option<usize>, Box<dyn Error>> {
    let mut env = Env::new(seed, true, false);
    env.enable_exposure_capture()?;
    let mut setup = GameSetup::from(leg.decks.map(|deck| pair[deck].clone()).to_vec());
    setup.decklists = DecklistDisclosure::Closed.into();
    let (mut obs, _) = env.reset(setup)?;
    let mut holds = Default::default();
    digest.update(&seed.to_le_bytes());
    for deck in leg.decks.map(|deck| &pair[deck].name) {
        digest.update(&(deck.len() as u64).to_le_bytes());
        digest.update(deck.as_bytes());
    }
    for _ in 0..MAX_DECISIONS {
        let seat = obs.agent.player_index as usize;
        let policy = usize::from(seat != leg.candidate);
        let start = Instant::now();
        let action = selectors[policy].select_action(&obs, Some(MAX_ACTIONS))?;
        let elapsed = start.elapsed().as_nanos() as u64;
        metrics[policy].choice(&obs, action, elapsed);
        probe_holds(&mut holds, &mut metrics[policy], &obs, action);
        let chosen = &obs.action_space.actions[action];
        for value in [
            seat,
            obs.action_space.actions.len(),
            action,
            chosen.focus.len(),
        ] {
            digest.update(&(value as u64).to_le_bytes());
        }
        digest.update(&[
            chosen.action_type as u8,
            chosen.declared.map_or(2, u8::from),
            chosen.spell_profile,
        ]);
        for object in &chosen.focus {
            digest.update(&object.to_le_bytes());
        }
        let (next, _, done, truncated, _) = env.step(action as i64)?;
        if truncated {
            return Err("game truncated".into());
        }
        if done {
            let winner = env.winner_index();
            digest.update(&[winner.map_or(2, |seat| seat as u8)]);
            let counts: CardCapture = serde_json::from_str(&env.card_capture_json()?)?;
            let combat = counts.capture.exposure;
            for (policy, totals) in metrics.iter_mut().enumerate() {
                let seat = leg.candidate ^ policy;
                totals.attackers += combat.attackers_committed[seat];
                totals.chumps += combat.attackers_lost_for_nothing[seat];
            }
            return Ok(winner.map(|seat| usize::from(seat != leg.candidate)));
        }
        obs = next;
    }
    Err(format!("game exceeded {MAX_DECISIONS} decisions").into())
}

fn mean(samples: &[f64]) -> f64 {
    samples.iter().sum::<f64>() / samples.len() as f64
}

/// Resample whole four-game deals. The paired games are not independent.
fn score(blocks: &[f64]) -> Value {
    let estimate = mean(blocks);
    let mut rng = ChaCha8Rng::seed_from_u64(529);
    let mut interval: Vec<_> = (0..5_000)
        .map(|_| {
            (0..blocks.len())
                .map(|_| blocks[rng.gen_range(0..blocks.len())])
                .sum::<f64>()
                / blocks.len() as f64
        })
        .collect();
    interval.sort_unstable_by(f64::total_cmp);
    let spread = (blocks.len() > 1).then(|| {
        (blocks.iter().map(|x| (x - estimate).powi(2)).sum::<f64>() / (blocks.len() - 1) as f64)
            .sqrt()
    });
    json!({
        "mean": estimate,
        "lo": interval[125],
        "hi": interval[4_874],
        "deal_sd": spread,
    })
}

fn bench(
    decks: &[PlayerConfig],
    schedule_seed: u64,
    deals: usize,
    policies: [Heuristic; 2],
) -> Result<Value, Box<dyn Error>> {
    let start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(schedule_seed);
    let mut metrics: [Play; 2] = Default::default();
    let mut digest = blake3::Hasher::new();
    let mut blocks = Vec::with_capacity(deals);
    let mut sampled_pools = BTreeSet::new();
    let mut counts = [0, 0, 0]; // candidate wins, control wins, draws
    for _ in 0..deals {
        // Independent pairs across deals, distinct pools within each deal.
        let first = rng.gen_range(0..decks.len());
        let mut second = rng.gen_range(0..decks.len() - 1);
        second += usize::from(second >= first);
        sampled_pools.extend([first, second]);
        let pair = [&decks[first], &decks[second]];
        let seed = rng.gen::<u64>();
        let mut points = 0.0;
        for leg in LEGS {
            let winner = play_leg(seed, pair, leg, policies.clone(), &mut metrics, &mut digest)
                .map_err(|error| {
                    format!(
                        "seed {seed}, pools {} and {}, leg {leg:?}: {error}",
                        pair[0].name, pair[1].name
                    )
                })?;
            counts[winner.unwrap_or(2)] += 1;
            points += winner.map_or(0.5, |policy| f64::from(policy == 0));
        }
        blocks.push(points / LEGS.len() as f64);
    }
    let [candidate, control] = metrics.map(Play::summary);
    Ok(json!({
        "pools": decks.len(),
        "sampled_pools": sampled_pools.len(),
        "schedule_seed": schedule_seed,
        "deals": deals,
        "wins": counts[0],
        "losses": counts[1],
        "draws": counts[2],
        "score": score(&blocks),
        "seconds": start.elapsed().as_secs_f64(),
        "action_digest": digest.finalize().to_hex().as_str(),
        "candidate": candidate,
        "control": control,
    }))
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(root.join("experiments/data.manifest.json"))?)?;
    let mut selected = args.levers;
    let levers: Vec<_> = LEVERS
        .iter()
        .filter_map(|&(name, field)| field(&mut selected).then_some(name))
        .collect();
    let policies = [Heuristic::with_levers(args.levers), Heuristic::default()];
    for set in args.sets {
        let path = set.corpus_path();
        let artifact = manifest
            .files
            .get(path)
            .ok_or_else(|| format!("no artifact for {path}"))?;
        let decks = playable_decks(&root, path, artifact, args.split)?;
        let result = bench(&decks, set.seed(args.split), args.deals, policies.clone())?;
        if levers.is_empty()
            && (result["score"]["mean"] != 0.5
                || result["score"]["deal_sd"]
                    .as_f64()
                    .is_some_and(|sd| sd != 0.0))
        {
            return Err(format!(
                "{} all-off self-play was not exactly mirrored: {result}",
                set.name()
            )
            .into());
        }
        println!(
            "{}",
            json!({
                "set": set.name(),
                "split": args.split.name(),
                "corpus_sha256": artifact.sha256,
                "max_actions": MAX_ACTIONS,
                "debug_assertions": cfg!(debug_assertions),
                "levers": levers,
                "result": result,
            })
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut argv = std::env::args().skip(1).peekable();
    if argv.peek().is_some_and(|arg| arg == "--help") {
        println!("{USAGE}");
        println!(
            "levers: {}",
            LEVERS
                .iter()
                .map(|&(name, _)| name)
                .collect::<Vec<_>>()
                .join(",")
        );
        return ExitCode::SUCCESS;
    }
    match Args::parse(argv).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levers_are_opt_in_and_names_must_be_unique() {
        let parse = |extra: &[&str]| {
            Args::parse(
                ["--split", "train", "--deals", "1"]
                    .into_iter()
                    .chain(extra.iter().copied())
                    .map(str::to_owned),
            )
        };
        let mut default = parse(&[]).unwrap().levers;
        for &(name, field) in LEVERS {
            assert!(!*field(&mut default));
            let mut selected = parse(&["--levers", name]).unwrap().levers;
            for &(other, read) in LEVERS {
                assert_eq!(*read(&mut selected), name == other);
            }
        }
        for invalid in ["", "reply_loses", "reply_losses,reply_losses"] {
            assert!(parse(&["--levers", invalid]).is_err());
        }
    }

    #[test]
    fn each_policy_gets_each_deck_on_play_and_draw() {
        let candidate_placements: BTreeSet<_> = LEGS
            .iter()
            .map(|leg| (leg.candidate, leg.decks[leg.candidate]))
            .collect();
        assert_eq!(
            candidate_placements,
            [(0, 0), (0, 1), (1, 0), (1, 1)].into()
        );
        for swap in LEGS.chunks_exact(2) {
            assert_eq!(swap[0].decks, swap[1].decks);
            assert_ne!(swap[0].candidate, swap[1].candidate);
        }
    }

    #[test]
    fn mirrored_games_cancel_seat_advantage_and_share_probes() {
        let deck = |name, spell: &str| {
            PlayerConfig::new(
                name,
                [(spell, 15), ("Mountain", 25)]
                    .into_iter()
                    .map(|(card, count)| (card.to_owned(), count))
                    .collect(),
            )
        };
        let decks = [
            deck("burn", "Lightning Strike"),
            deck("creatures", "Fire Nation Cadets"),
        ];
        let result = bench(&decks, 534, 1, Default::default()).unwrap();
        assert_eq!(result["score"]["mean"], 0.5);
        assert_eq!(result["wins"], 2);
        assert_eq!(result["losses"], 2);
        for probe in [
            "decisions",
            "attackers_declared",
            "attackers_committed",
            "casts",
            "main_phase_holds",
        ] {
            assert_eq!(result["candidate"][probe], result["control"][probe]);
        }
    }

    #[test]
    fn instant_conversion_stops_at_the_next_own_turn() {
        let deck = |name| PlayerConfig::new(name, BTreeMap::from([("Mountain".into(), 40)]));
        let (mut obs, _) = Env::new(1, true, false)
            .reset(vec![deck("a"), deck("b")])
            .unwrap();
        assert_eq!(obs.agent.player_index, 0);
        let active = obs.agent.id;
        obs.turn.turn_number = 3;
        obs.turn.active_player_id = active;
        obs.action_space.actions[0].action_type = ActionType::PriorityCastSpell;
        obs.action_space.actions[0].focus = vec![101];
        obs.action_space.actions[0].spell_profile = 0;
        let mut pending = [
            BTreeMap::from([((101, 0), 3), ((102, 0), 3)]),
            BTreeMap::new(),
        ];
        let mut totals = Play::default();
        probe_holds(&mut pending, &mut totals, &obs, 0);
        assert_eq!(totals.held_instants_cast, 1);
        obs.turn.turn_number = 4;
        obs.turn.active_player_id = obs.opponent.id;
        obs.action_space.actions[0].action_type = ActionType::PriorityPassPriority;
        probe_holds(&mut pending, &mut totals, &obs, 0);
        assert!(pending[0].contains_key(&(102, 0)));
        obs.turn.turn_number = 5;
        obs.turn.active_player_id = active;
        obs.action_space.actions[0].action_type = ActionType::PriorityCastSpell;
        obs.action_space.actions[0].focus = vec![102];
        probe_holds(&mut pending, &mut totals, &obs, 0);
        assert_eq!(totals.held_instants_cast, 1);
        assert!(pending[0].is_empty());
    }

    #[test]
    fn bootstrap_keeps_each_deal_together() {
        let result = score(&[0.25, 0.75]);
        assert_eq!(result["mean"], 0.5);
        assert_eq!(result["lo"], 0.25);
        assert_eq!(result["hi"], 0.75);
        assert!(result["deal_sd"].as_f64().unwrap() > 0.0);
        assert_eq!(score(&[0.5; 4])["deal_sd"], 0.0);
    }
}
