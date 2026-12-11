"""Big Scene (w384l12-p6) x 9-set real-17Lands geometric Jace curriculum.

Exploratory four-arm Colab study combining standing `tla-v4` Scene `W384L12_P6`
(41.4M, RMSNorm + SwiGLU, EMA export), all nine real 17Lands trophy corpora
(`FDN, VOW, FRA, TLA, FIN, TMT, MSH, HOB, SPM`, ~2,360 eligible nonbasic cards),
observe-only Periodic CRN Progress Probes, cohort-stratified telemetry, and
Warmup-Stable-Decay (WSD) learning rates over 2,500 updates.

Arms (seed 40902, packed on shared `colab-g4-s8` or `colab-l4-4x-s2` fallback):
- `flat-9set`: WSD control on all nine sets from u1 (decay u1501..2500).
- `jace-geometric-fast`: cross-set card-pool doubling 64 -> 128 -> 256 -> 512
  -> 1024 -> full every 150u (full at u750, decay u1501..2500).
- `jace-geometric-slow`: same nested card-pool ladder every 250u (full at
  u1250, decay u1751..2500).
- `set-by-set-9`: uniform set-by-set expansion every 100u in E1 + release order
  (full at u800, decay u1501..2500).

Held-out evaluations run locally on M4 Max MLX (`ETUDE_EVAL_WORKERS=1`) over
disjoint playable held-out pools in all nine sets (16 deals/set on the ladder,
32 deals/set at u2500 vs native-v4 and direct head-to-head; 32 disjoint deals
fit inside FIN's 76 playable held-out pools).

    uv run etude check experiments/big_scene_9set_jace.py
    doppler run -p manabot -c prd -- uv run etude launch \
      experiments/big_scene_9set_jace.py --revision COMMIT \
      --rent colab-g4-s8 --source r2://manabot/jobs --quote
    ETUDE_EVAL_WORKERS=1 uv run etude eval experiments/big_scene_9set_jace.py \
      --source r2://manabot/jobs
    uv run etude report experiments/big_scene_9set_jace.py \
      --source r2://manabot/jobs --open
"""

from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
import re
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Aligned,
    Benchmark,
    CheckpointSlot,
    Code,
    Environment,
    Match,
    Seating,
)
from etude.eval.result import Emit
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score, markdown_file
from etude.train.tracking import track
import numpy as np

from manabot.eval.batch_play import play_deals
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal as TrophyDeal,
    filtered_pool_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.files import atomic_json
from manabot.infra.provenance import source_bundle_sha256
from manabot.pools import Pool
from manabot.recipes import limited_pools, tla_trophy
from manabot.recipes.limited_pools import (
    POPULATIONS,
    Population,
    corpus_input,
    deck,
    playable_population_pools,
)
from manabot.recipes.tla_trophy_cohort import LARGE
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.deck_schedule import DeckSchedule, DeckStage
from manabot.training.decks import UniformDecks
from manabot.training.learning import WsdSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import self_play_report
import managym

type Arm = Literal[
    "flat-9set",
    "jace-geometric-fast",
    "jace-geometric-slow",
    "set-by-set-9",
]
ARMS: tuple[Arm, ...] = (
    "flat-9set",
    "jace-geometric-fast",
    "jace-geometric-slow",
    "set-by-set-9",
)
# E1/E3 order for the first four sets, then release order for the five additions.
SET_EXPANSION_ORDER: tuple[Population, ...] = (
    "FDN",
    "VOW",
    "FRA",
    "TLA",
    "FIN",
    "SPM",
    "TMT",
    "HOB",
    "MSH",
)

UPDATES = 2_500
CHECKPOINT_EVERY = 250
SEEDS = (40902,)
LADDER_UPDATES = (750, 1250, 1750, UPDATES)
SCORED_UPDATES = (1, *LADDER_UPDATES)

WARMUP_UPDATES = 25
PEAK_LR = 1e-4
FINAL_LR = 1e-5
PROBE_EVERY = 50
# 63 deals = 7 per set across all 9 sets (252g/cell; 504g single-cohort, 1,008g two-cohort).
PROBE_DEALS = 63

JACE_POOL_SIZES: tuple[int, ...] = (64, 128, 256, 512, 1024)
# Cap projected early stages to 1,024 deterministic train pools/set (~115k total
# decks vs ~415k) so UniformDecks admission stays ~2.7 GiB RSS; the final `full`
# stage uses all 69,178 unchanged real train pools.
JACE_PROJECTED_POOLS_PER_SET = 1024
JACE_SUBSAMPLE_SEED = 7330

BASE_DEALS = range(16)
EXTRA_DEALS = range(16, 32)
ENDPOINT_DEALS = range(32)
DEAL_SEEDS: dict[Population, int] = {
    "FDN": 54000,
    "VOW": 58200,
    "FRA": 71600,
    "TLA": 40900,
    "FIN": 75100,
    "TMT": 76200,
    "MSH": 77300,
    "HOB": 78400,
    "SPM": 79500,
}

COLORS = "WUBRG"
COLOR_LETTERS = dict(
    zip(("White", "Blue", "Black", "Red", "Green"), COLORS, strict=True)
)
CARD_COLOR_CYCLE = "WUBRGWUBRGMC"


@dataclass(frozen=True, slots=True)
class DraftCard:
    colors: frozenset[str]
    category: Literal["land", "creature", "spell"]
    mana_value: int
    basic: bool
    land_mana_colors: frozenset[str]


@dataclass(frozen=True, slots=True)
class StageAudit:
    nonbasic_vocabulary_size: int
    categories: dict[str, int]
    main_replaced_share: float
    main_unavailable_share: float
    duplicate_nonbasic_copy_share: float
    spell_color_share: dict[str, float]


def _land_mana_colors(text: str) -> frozenset[str]:
    outputs = re.findall(r"\badd ([^.;\n]+)", text.lower())
    colors = {
        color
        for output in outputs
        for color in re.findall(r"\{([WUBRGC])\}", output.upper())
    }
    if any("mana of any color" in output for output in outputs) or (
        "search your library for a basic land" in text.lower()
    ):
        colors.update(COLORS)
    return frozenset(colors)


def draft_cards(pools: Sequence[Pool]) -> dict[str, DraftCard]:
    names = {name for pool in pools for name in pool.cards | pool.human_build}
    eligible = {
        row["registry_name"]
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if row["eligibility"] == "eligible"
    }
    cards: dict[str, DraftCard] = {}
    for row in json.loads(managym.card_definitions_json()):
        name = row["name"]
        if name not in names or name not in eligible or row["is_token"]:
            continue
        types = row["types"]["types"]
        cost = row["mana_cost"]
        if row["color_override"] is not None:
            colors = {COLOR_LETTERS[color] for color in row["color_override"]}
        elif cost is not None:
            colors = {color for i, color in enumerate(COLORS) if cost["cost"][i]}
            additional = set(cost.get("monocolored_hybrid", ()))
            additional.update(
                color for pair in cost.get("hybrid", ()) for color in pair
            )
            colors.update(
                COLOR_LETTERS[color] for color in additional & COLOR_LETTERS.keys()
            )
        else:
            colors = set()
        category: Literal["land", "creature", "spell"] = (
            "land"
            if "Land" in types
            else "creature"
            if "Creature" in types
            else "spell"
        )
        cards[name] = DraftCard(
            colors=frozenset(colors),
            category=category,
            mana_value=cost["mana_value"] if cost is not None else 0,
            basic="basic" in row["supertypes"],
            land_mana_colors=_land_mana_colors(row["text_box"])
            if category == "land"
            else frozenset(),
        )
    if missing := names - cards.keys():
        raise ValueError(f"no eligible draft card profiles for {sorted(missing)}")
    return cards


def _normalized_frequency(
    train_by_set: Mapping[Population, Sequence[Pool]],
) -> dict[str, float]:
    """Equal-set-weight card copy rate so large corpora do not crowd out small sets."""
    rates: dict[str, float] = {}
    for pools in train_by_set.values():
        counts: Counter[str] = Counter()
        for pool in pools:
            counts.update(pool.human_build)
        scale = 1.0 / len(pools)
        for name, copies in counts.items():
            rates[name] = rates.get(name, 0.0) + copies * scale
    return rates


def _color_bucket(card: DraftCard) -> str:
    if len(card.colors) == 1:
        return next(iter(card.colors))
    return "M" if card.colors else "C"


def _nested_order(
    cards: Mapping[str, DraftCard],
    frequency: Mapping[str, float],
) -> tuple[str, ...]:
    buckets: dict[str, deque[str]] = defaultdict(deque)
    nonbasics = sorted(
        (name for name, card in cards.items() if not card.basic),
        key=lambda name: (-frequency.get(name, 0.0), name),
    )
    for name in nonbasics:
        buckets[_color_bucket(cards[name])].append(name)
    ordered: list[str] = []
    while len(ordered) < len(nonbasics):
        for color in CARD_COLOR_CYCLE:
            if buckets[color]:
                ordered.append(buckets[color].popleft())
    return tuple(ordered)


def _replacement_order(
    name: str,
    allowed: frozenset[str],
    cards: Mapping[str, DraftCard],
    frequency: Mapping[str, float],
) -> tuple[str, ...]:
    old = cards[name]
    choices = [new for new in allowed if cards[new].category == old.category]
    if not choices:
        raise ValueError(f"nested pool has no {old.category} replacement for {name}")

    def color_change(new: str) -> int:
        candidate = cards[new]
        if old.category == "land":
            return len(candidate.land_mana_colors ^ old.land_mana_colors)
        return len(candidate.colors - old.colors)

    best = min(map(color_change, choices))
    return tuple(
        sorted(
            (new for new in choices if color_change(new) == best),
            key=lambda new: (
                abs(cards[new].mana_value - old.mana_value),
                -frequency.get(new, 0.0),
                new,
            ),
        )
    )


def _project(
    pool: Pool,
    allowed: frozenset[str],
    replacements: Mapping[str, tuple[str, ...]],
) -> managym.Deck:
    main = {name: n for name, n in pool.human_build.items() if name in allowed}
    for name in sorted(pool.human_build.keys() - allowed):
        choices = replacements[name]
        for _ in range(pool.human_build[name]):
            new = next(
                (choice for choice in choices if main.get(choice, 0) < 4), choices[0]
            )
            main[new] = main.get(new, 0) + 1
    sideboard = {
        name: count - main.get(name, 0)
        for name, count in pool.cards.items()
        if name in allowed and count > main.get(name, 0)
    }
    return managym.Deck(main, sideboard)


def _subsample_by_set(
    train_by_set: Mapping[Population, tuple[Pool, ...]],
    limit: int,
) -> dict[Population, tuple[Pool, ...]]:
    rng = np.random.default_rng(JACE_SUBSAMPLE_SEED)
    sampled: dict[Population, tuple[Pool, ...]] = {}
    for pop in POPULATIONS:
        pools = train_by_set[pop]
        if len(pools) <= limit:
            sampled[pop] = pools
        else:
            indices = sorted(rng.choice(len(pools), size=limit, replace=False).tolist())
            sampled[pop] = tuple(pools[i] for i in indices)
    return sampled


def _audit_stage(
    pools: Sequence[Pool],
    decks: Sequence[managym.Deck],
    nonbasics: frozenset[str],
    cards: Mapping[str, DraftCard],
) -> StageAudit:
    copies: Counter[str] = Counter()
    spell_colors: Counter[str] = Counter()
    replaced = unavailable = nonbasic_copies = duplicate_nonbasics = 0
    for pool, projected in zip(pools, decks, strict=True):
        copies.update(projected.main)
        for name, count in projected.main.items():
            card = cards[name]
            replaced += max(count - pool.human_build.get(name, 0), 0)
            if not card.basic:
                unavailable += max(count - pool.cards.get(name, 0), 0)
                nonbasic_copies += count
                duplicate_nonbasics += count - 1
            if card.category != "land":
                for color in card.colors:
                    spell_colors[color] += count
    main_copies = max(copies.total(), 1)
    color_total = max(spell_colors.total(), 1)
    return StageAudit(
        nonbasic_vocabulary_size=len(nonbasics),
        categories=dict(Counter(cards[name].category for name in nonbasics)),
        main_replaced_share=replaced / main_copies,
        main_unavailable_share=unavailable / main_copies,
        duplicate_nonbasic_copy_share=duplicate_nonbasics / max(nonbasic_copies, 1),
        spell_color_share={
            color: spell_colors[color] / color_total for color in COLORS
        },
    )


def _build_jace_roster(
    train_by_set: Mapping[Population, tuple[Pool, ...]],
    stage_updates: int,
) -> tuple[UniformDecks, DeckSchedule, dict[str, StageAudit]]:
    all_train = [pool for pools in train_by_set.values() for pool in pools]
    cards = draft_cards(all_train)
    basics = {name for name, card in cards.items() if card.basic}
    frequency = _normalized_frequency(train_by_set)
    order = _nested_order(cards, frequency)
    if JACE_POOL_SIZES[-1] >= len(order):
        raise ValueError(
            f"nested pool ladder {JACE_POOL_SIZES} exceeds {len(order)} eligible nonbasics"
        )

    sampled = _subsample_by_set(train_by_set, JACE_PROJECTED_POOLS_PER_SET)
    stage_names = [*(f"cards-{size}" for size in JACE_POOL_SIZES), "full"]
    decks: list[managym.Deck] = []
    entry_ids: list[str] = []
    group_names: list[str] = []
    group_sizes: list[int] = []
    audit: dict[str, StageAudit] = {}

    for size in JACE_POOL_SIZES:
        stage_name = f"cards-{size}"
        nonbasics = frozenset(order[:size])
        allowed = nonbasics | basics
        replacements = {
            name: _replacement_order(name, nonbasics, cards, frequency)
            for name in frequency.keys() - allowed
        }
        stage_pools: list[Pool] = []
        stage_decks: list[managym.Deck] = []
        for pop in POPULATIONS:
            projected = tuple(
                _project(pool, allowed, replacements) for pool in sampled[pop]
            )
            decks.extend(projected)
            entry_ids.extend(f"{stage_name}:{pop}:{pool.id}" for pool in sampled[pop])
            group_names.append(f"{stage_name}:{pop}")
            group_sizes.append(len(projected))
            stage_pools.extend(sampled[pop])
            stage_decks.extend(projected)
        audit[stage_name] = _audit_stage(stage_pools, stage_decks, nonbasics, cards)

    full_decks: list[managym.Deck] = []
    for pop in POPULATIONS:
        real_decks = tuple(deck(pool) for pool in train_by_set[pop])
        decks.extend(real_decks)
        entry_ids.extend(f"full:{pop}:{pool.id}" for pool in train_by_set[pop])
        group_names.append(f"full:{pop}")
        group_sizes.append(len(real_decks))
        full_decks.extend(real_decks)
    audit["full"] = _audit_stage(all_train, full_decks, frozenset(order), cards)

    num_sets = len(POPULATIONS)
    stages = tuple(
        DeckStage(
            name=name,
            weights=tuple(
                1.0 / num_sets if idx // num_sets == stage_index else 0.0
                for idx in range(len(group_names))
            ),
            updates=None if stage_index == len(stage_names) - 1 else stage_updates,
            blend_updates=0 if stage_index == 0 else 10,
        )
        for stage_index, name in enumerate(stage_names)
    )
    source = UniformDecks(
        decks=tuple(decks),
        entry_ids=tuple(entry_ids),
        group_sizes=tuple(group_sizes),
        decklists="closed",
        sampling="uniform-independent-v1",
    )
    schedule = DeckSchedule(
        groups=tuple(group_names),
        stages=stages,
        same_group_prob=1.0,
    )
    return source, schedule, audit


def _build_set_roster(
    train_by_set: Mapping[Population, tuple[Pool, ...]],
    populations: Sequence[Population],
) -> UniformDecks:
    return UniformDecks(
        decks=tuple(deck(pool) for pop in populations for pool in train_by_set[pop]),
        entry_ids=tuple(
            f"{pop}:{pool.id}" for pop in populations for pool in train_by_set[pop]
        ),
        group_sizes=tuple(len(train_by_set[pop]) for pop in populations),
        decklists="closed",
        sampling="uniform-independent-v1",
    )


def _set_schedule(arm: Literal["flat-9set", "set-by-set-9"]) -> DeckSchedule:
    if arm == "flat-9set":
        num_sets = len(POPULATIONS)
        return DeckSchedule(
            groups=POPULATIONS,
            stages=(
                DeckStage(
                    name="all-9set",
                    weights=(1.0 / num_sets,) * num_sets,
                    updates=None,
                    blend_updates=0,
                ),
            ),
            same_group_prob=1.0,
        )
    num_sets = len(SET_EXPANSION_ORDER)
    stages = tuple(
        DeckStage(
            name=f"add-{pop}",
            weights=(1.0 / (index + 1),) * (index + 1)
            + (0.0,) * (num_sets - index - 1),
            updates=None if index == num_sets - 1 else 100,
            blend_updates=0 if index == 0 else 10,
        )
        for index, pop in enumerate(SET_EXPANSION_ORDER)
    )
    return DeckSchedule(
        groups=SET_EXPANSION_ORDER,
        stages=stages,
        same_group_prob=1.0,
    )


def wsd_schedule(arm: Arm) -> WsdSchedule:
    """Plateau across expansion stages, then cosine decay during final consolidation."""
    if arm == "jace-geometric-slow":
        return WsdSchedule(
            peak_lr=PEAK_LR,
            final_lr=FINAL_LR,
            decay_start_update=1751,
            decay_updates=750,
            decay_kind="cosine",
        )
    return WsdSchedule(
        peak_lr=PEAK_LR,
        final_lr=FINAL_LR,
        decay_start_update=1501,
        decay_updates=1000,
        decay_kind="cosine",
    )


class Config(tla_trophy.Config):
    arm: Arm
    updates: int = UPDATES
    checkpoint_every: int = CHECKPOINT_EVERY
    progress_probe_every: int = PROBE_EVERY
    progress_probe_deals: int = PROBE_DEALS


def _load_train_pools() -> dict[Population, tuple[Pool, ...]]:
    return {pop: playable_population_pools(pop, "train") for pop in POPULATIONS}


def build_settings(
    config: Config,
) -> tuple[SelfPlay, dict[str, StageAudit]]:
    train_by_set = _load_train_pools()
    audit: dict[str, StageAudit] = {}
    if config.arm == "jace-geometric-fast":
        source, schedule, audit = _build_jace_roster(train_by_set, stage_updates=150)
    elif config.arm == "jace-geometric-slow":
        source, schedule, audit = _build_jace_roster(train_by_set, stage_updates=250)
    elif config.arm == "set-by-set-9":
        source = _build_set_roster(train_by_set, SET_EXPANSION_ORDER)
        schedule = _set_schedule("set-by-set-9")
    else:
        source = _build_set_roster(train_by_set, POPULATIONS)
        schedule = _set_schedule("flat-9set")

    base = tla_trophy.settings(
        config,
        scene=tla_trophy.W384L12_P6,
        schedule_steps=LARGE.updates,
        deck_source=source,
        deck_schedule=schedule,
    )
    learning = base.learning.model_copy(
        update={
            "warmup_updates": WARMUP_UPDATES,
            "wsd_schedule": wsd_schedule(config.arm),
        }
    )
    return base.model_copy(update={"learning": learning}), audit


def train(config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution

    settings, audit = build_settings(config)
    admit_execution(settings.device)
    with track(clocks=CLOCKS, config=config) as run:
        if audit:
            atomic_json(
                run.out / "deck-pool-audit.json",
                {name: asdict(row) for name, row in audit.items()},
            )
        self_play(settings, run, updates=config.updates)


def training_jobs(
    revision: str | None = None,
    hours: float = 120.0,
    usd_per_run: float = 6.0,
) -> list[TrainingJob[Config]]:
    preset = replace(
        LARGE,
        updates=UPDATES,
        checkpoint_every=CHECKPOINT_EVERY,
        seeds=SEEDS,
        max_hours=hours,
        max_usd=Decimal(str(usd_per_run)),
        max_attempts=16,
    )
    extra_inputs = tuple(corpus_input(pop) for pop in POPULATIONS if pop != "TLA")
    return [
        tla_trophy.training_job(
            arm,
            preset=preset,
            train=train,
            config=Config(arm=arm),
            smoke=tla_trophy.smoke_config(
                Config,
                arm=arm,
                progress_probe_every=1,
                progress_probe_deals=1,
            ),
            revision=revision,
            seeds=SEEDS,
            inputs=extra_inputs,
            resources=tla_trophy.training_resources(tla_trophy.W384L12_P6),
        )
        for arm in ARMS
    ]


# ---------------------------------------------------------------------------
# Held-out 9-set evaluation (local M4 Max MLX, ETUDE_EVAL_WORKERS=1)


class Deal(TrophyDeal):
    population: Population


def _held_out_deal(population: Population, index: int, update: int) -> Deal:
    return Deal(
        population=population,
        first=2 * index,
        second=2 * index + 1,
        seed=DEAL_SEEDS[population] + index,
        precision="float32" if update == 1 else "bf16",
    )


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    deal = Deal.model_validate(match.config)
    pools = playable_population_pools(deal.population, "held_out")
    return filtered_pool_pairing(
        deal,
        pools,
        corpus_input(deal.population).sha256,
        arena=f"big-scene-9set-{deal.population.lower()}",
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec)


def _eval_job(
    name: str,
    population: Population,
    environment: Environment,
    checkpoint: CheckpointRecord,
    deals: Iterable[int],
    opponent: Code | Aligned,
    games: int,
) -> EvalJob:
    update = int(checkpoint.at["updates"])
    deal_list = list(deals)
    return EvalJob(
        play_batch=play_batch,
        checkpoints=(checkpoint,),
        tournament=Benchmark(
            name=name,
            environment=environment,
            seatings=tuple(
                Seating(
                    name=f"{name} deal {i + 1}",
                    players=(CheckpointSlot(), opponent),
                    config=_held_out_deal(population, i, update),
                    games=games,
                    tags=(f"{population.lower()}-native-v4",)
                    if isinstance(opponent, Code)
                    else (),
                )
                for i in deal_list
            ),
            rollups=CARD_ROLLUPS,
        ),
        inputs=(corpus_input(population),),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        workers=1,
        max_hours=2.0,
        max_usd=Decimal("0.06"),
        max_attempts=1,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    checkpoints: dict[tuple[str, int, int], tuple[str, CheckpointRecord]] = {}
    for run in state.runs:
        if run.launch not in ARMS or run.seed not in SEEDS:
            continue
        for checkpoint in run.checkpoints:
            update = int(checkpoint.at.get("updates", 0))
            if update in SCORED_UPDATES:
                checkpoints[run.launch, run.seed, update] = (run.job, checkpoint)
    if not checkpoints:
        return []

    line_count = Counter(line.job for line in state.lines if line.role == "policy")
    files = source_bundle_sha256(
        [
            *scoring_sources(),
            Path(limited_pools.__file__).resolve(),
            Path(__file__).resolve(),
        ]
    )
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    card_digest = managym.world_identity()["card_digest"]
    pairs = [(left, right) for left, right in combinations(ARMS, 2)]
    jobs: list[EvalJob] = []

    for population in POPULATIONS:
        prefix = population.lower()
        environment = Environment(
            name=f"big-scene-9set-{prefix}",
            files=files,
            config={
                "population": population,
                "pools": corpus_input(population).sha256,
                "heuristic_version": HEURISTIC_VERSION,
                "card_digest": card_digest,
            },
        )
        for (arm, seed, update), (job, checkpoint) in sorted(checkpoints.items()):
            smoke = update == 1
            jobs.append(
                _eval_job(
                    f"{prefix}-native-v4-{'smoke' if smoke else '16'}-{arm}-{seed}-u{update}",
                    population,
                    environment,
                    checkpoint,
                    range(1) if smoke else BASE_DEALS,
                    heuristic,
                    line_count[job],
                )
            )
            if update == UPDATES:
                jobs.append(
                    _eval_job(
                        f"{prefix}-native-v4-extra-16-{arm}-{seed}-u{update}",
                        population,
                        environment,
                        checkpoint,
                        EXTRA_DEALS,
                        heuristic,
                        line_count[job],
                    )
                )

        for left, right in pairs:
            for seed in SEEDS:
                anchor = checkpoints.get((left, seed, UPDATES))
                rival = checkpoints.get((right, seed, UPDATES))
                if anchor is None or rival is None:
                    continue
                job, checkpoint = anchor
                rival_job, _ = rival
                jobs.append(
                    _eval_job(
                        f"{prefix}-h2h-{left}-{seed}-vs-{right}-{seed}-u{UPDATES}",
                        population,
                        environment,
                        checkpoint,
                        ENDPOINT_DEALS,
                        Aligned(
                            clock="updates",
                            job=rival_job,
                            seed=seed,
                            role="policy",
                        ),
                        line_count[job],
                    )
                )
    return jobs


def report() -> Report:
    curves = tuple(
        Curve(
            title=f"{population} held-out score against native-v4",
            matches=Matches(tag=f"{population.lower()}-native-v4"),
        )
        for population in POPULATIONS
    )
    return self_play_report(other_metrics=True).model_copy(
        update={
            "title": "Big Scene 9-set geometric Jace curriculum with CRN probes and WSD LR",
            "summary": (
                "Exploratory single-seed u2500 Colab screen comparing flat 9-set "
                "self-play, fast and slow cross-set geometric Jace card-pool "
                "curricula, and uniform set-by-set expansion on Scene w384l12-p6."
            ),
            "tier": "experiment",
            "tags": ("training", "curriculum", "scene", "multi-set", "wsd"),
            "baseline": "flat-9set",
            "clock": "updates",
            "score": Score(table="plays", value="score", reference=0.5, range=(0, 1)),
            "evals": curves,
            "body": markdown_file("reports/big_scene_9set_jace.md"),
        }
    )
