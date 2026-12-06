"""Train matched Scene policies and replay their TLA and FDN comparisons."""

from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from functools import cache, partial
from pathlib import Path

from etude.checkpoints import CheckpointRecord, CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Emit
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score, markdown_file

from experiments import tla_frontier as frontier
from experiments.tla_scene_parity import CONTROLS
from manabot.eval.agent_loader import (
    EvalTarget,
    clear_backend_cache,
    load_with_precision,
)
from manabot.eval.agents import (
    CheckpointInputs,
    PolicyCache,
    UnadmittedPolicyRows,
    read_checkpoint_inputs,
)
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal,
    filtered_pool_pairing,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.inference import PolicyRows
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import (
    corpus_input,
    corpus_path,
    deck,
    read_playable_pools,
    read_pools,
)
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.panels import ML, PERF
import managym

ARENA = "tla-scene-object-stats"
FDN_ARENA = f"{ARENA}-fdn"
FDN_CORPUS = frontier.ROOT / "experiments/data/mtg540/pools-v1/corpus.json"
FDN_CORPUS_SHA256 = "e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2"
FDN_DEALS = tuple(held_out_deal(index) for index in range(64))
V1_REVISION = "50dd3c8fa900ed19ac9eb83c36eefa7c19950498"
SMOKE = "scene-v2-smoke"
V1 = "scene-v1-medium"
V2 = "scene-v2-medium"
SMOKE_SEED = 60901
SEEDS = (60903, 60904)
NATIVE = "native-v4"
BOOTSTRAP_SEED = 60992001
OVERLAPPING_DEALS = frozenset({5, 6, 8, 15, 26, 27, 30, 35, 38, 49})
PANEL = tuple(i for i in range(74) if i not in OVERLAPPING_DEALS)
COMPARISONS = (
    "v2-v1",
    "v2-v1-equal-time",
    "v2-v11",
    "v1-v11",
    "v2-native",
    "v1-native",
    "v2-own-u50",
)


def training_jobs(
    revision: str = "HEAD",
) -> list[TrainingJob[frontier.FrontierConfig]]:
    validate_training_model(frontier.model(frontier.SMALL))
    setup = machine_setup(" --extra artifacts")
    config = frontier.FrontierConfig(
        size=frontier.SMALL,
        updates=400,
        streams=16,
        policy_input="scene",
        card_frames=True,
        checkpoint_every=50,
        checkpoint_weights="raw",
        unreadable_threshold=0.01,
    )
    smoke_config = config.model_copy(
        update={"device": "cpu", "updates": 1, "workers": 2, "streams": 2}
    )
    medium = TrainingJob(
        name=V2,
        train=frontier.train_input_comparison,
        config=config,
        smoke=smoke_config,
        seeds=SEEDS,
        repo=str(frontier.ROOT),
        revision=revision,
        setup=setup,
        max_hours=3.5,
        max_usd=Decimal("3.00"),
        max_attempts=1,
    )
    smoke = medium.model_copy(
        update={
            "name": SMOKE,
            "config": config.model_copy(update={"updates": 10, "checkpoint_every": 10}),
            "seeds": (SMOKE_SEED,),
            "max_hours": 0.5,
            "max_usd": Decimal("0.85"),
            "setup": setup
            + "uv run --no-sync python -c 'import torch; assert torch.cuda.is_available() "
            "and torch.cuda.is_bf16_supported()'\n"
            "uv run --no-sync --with pytest==9.0.2 python -m pytest -qs "
            "tests/training/test_scene_self_play.py "
            "-k 'train_mode_collection_and_learner_agree and cuda'\n",
        }
    )
    return [
        smoke,
        medium,
        medium.model_copy(
            update={
                "name": V1,
                "revision": V1_REVISION,
                "config": config.model_copy(update={"card_frames": False}),
                "smoke": smoke_config.model_copy(update={"card_frames": False}),
            }
        ),
    ]


@cache
def held_out_panel() -> tuple[Deal, ...]:
    """Verify the frozen panel against the native identities used in scoring."""
    training = {entry.identity for entry in frontier.corpus().decks}
    source = corpus_input()
    pools = read_pools(corpus_path(), source.sha256, "held_out")
    eligible = []
    for index in range(74):
        deal = held_out_deal(index)
        if training.isdisjoint(
            deck(pools[position]).identity for position in (deal.first, deal.second)
        ):
            eligible.append(index)
    if tuple(eligible) != PANEL or len(eligible) != 64:
        raise ValueError(
            f"TLA panel no longer matches the frozen deck-disjoint deals: {eligible}"
        )
    return tuple(held_out_deal(index) for index in PANEL)


def tag(comparison: str, seed: int) -> str:
    return f"{comparison}-{seed}"


def seating_name(label: str, deal: Deal) -> str:
    return f"{label}-deal-{deal.seed}"


def comparison_panel(comparison: str, deals: Sequence[Deal]) -> Sequence[Deal]:
    return deals[:16] if comparison == "v2-own-u50" else deals


def checkpoint_at_time(
    checkpoints: Sequence[CheckpointRecord], budget: float
) -> CheckpointRecord:
    return max(
        (
            checkpoint
            for checkpoint in checkpoints
            if checkpoint.at["training_seconds"] <= budget
        ),
        key=lambda checkpoint: checkpoint.at["updates"],
    )


def deal_seatings(
    label: str,
    candidate: CheckpointPlayer,
    opponent: CheckpointPlayer | Code,
    deals: Sequence[Deal],
) -> list[Seating[Deal]]:
    return [
        Seating(
            name=seating_name(label, deal),
            tags=(label,),
            players=(candidate, opponent),
            config=deal,
            games=1,
            seeds="one",
        )
        for deal in deals
    ]


def comparison_seatings(
    state: ExperimentState, deals: Sequence[Deal]
) -> list[Seating[Deal]]:
    seatings = []
    for seed, control in zip(SEEDS, CONTROLS, strict=True):
        v1 = frontier.one_run(state, V1, seed=seed)
        v2 = frontier.one_run(state, V2, seed=seed)
        if v1 is None or v2 is None:
            continue
        before = v1.checkpoints.at("updates", 400).last
        after = v2.checkpoints.at("updates", 400).last
        first = v2.checkpoints.at("updates", 50).last
        if before is None or after is None or first is None:
            continue
        v1_endpoint, v2_endpoint = (
            checkpoint_player(before.ref),
            checkpoint_player(after.ref),
        )
        retained, native = control.player(400), trophy_heuristic(NATIVE)
        budget = min(before.at["training_seconds"], after.at["training_seconds"])
        v1_timed = checkpoint_at_time(v1.checkpoints, budget)
        v2_timed = checkpoint_at_time(v2.checkpoints, budget)
        for label, candidate, opponent in (
            ("v2-v1", v2_endpoint, v1_endpoint),
            (
                "v2-v1-equal-time",
                checkpoint_player(v2_timed.ref),
                checkpoint_player(v1_timed.ref),
            ),
            ("v2-v11", v2_endpoint, retained),
            ("v1-v11", v1_endpoint, retained),
            ("v2-native", v2_endpoint, native),
            ("v1-native", v1_endpoint, native),
            ("v2-own-u50", v2_endpoint, checkpoint_player(first.ref)),
        ):
            seatings.extend(
                deal_seatings(
                    tag(label, seed),
                    candidate,
                    opponent,
                    comparison_panel(label, deals),
                )
            )
    return seatings


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.tla_scene_object_stats import play_batch

    smoke = frontier.one_run(state, SMOKE, seed=SMOKE_SEED)
    smoke_checkpoint = (
        None if smoke is None else smoke.checkpoints.at("updates", 10).last
    )
    if smoke_checkpoint is None:
        return []
    deals = held_out_panel()
    pools = corpus_input()
    environment = Environment(
        name=ARENA,
        files=source_bundle_sha256([*scoring_sources(), Path(__file__).resolve()]),
        config={
            "pools": pools.sha256,
            "deals": list(PANEL),
            "heuristic_version": NATIVE,
            "card_digest": managym.world_identity()["card_digest"],
        },
    )
    smoke_seatings = deal_seatings(
        tag("smoke", SMOKE_SEED),
        checkpoint_player(smoke_checkpoint.ref),
        trophy_heuristic(NATIVE),
        deals[:1],
    )
    comparisons = comparison_seatings(state, deals)
    return [
        EvalJob(
            play_batch=play_batch,
            tournament=Benchmark(
                name=f"{ARENA}-{stage}",
                environment=environment,
                seatings=tuple(seatings),
            ),
            inputs=(pools,),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=0.25 if stage == "smoke" else 1.5,
            max_usd=Decimal("0.40" if stage == "smoke" else "1.75"),
            max_attempts=1,
        )
        for stage, seatings in (("smoke", smoke_seatings), ("comparison", comparisons))
        if seatings
    ]


def report() -> Report:
    deals = tuple(held_out_deal(index) for index in PANEL)
    return Report(
        title="What explicit card frames buy Scene on TLA",
        summary=(
            "Card frames helped the smaller GRU early on held-out TLA, but "
            "the advantage faded and the expanded layout lost at equal time."
        ),
        tier="experiment",
        verdict="kept",
        tags=("scene", "architecture", "card-frames", "tla", "fdn"),
        revisit=(
            "Retest equal time with denser checkpoints and decisions that use the added fields.",
        ),
        lead=Curve(
            title="Expanded versus earlier layout at equal training time",
            matches=tuple(
                Matches(seating=seating_name(tag("v2-v1-equal-time", seed), deal))
                for seed in SEEDS
                for deal in deals
            ),
            caption="The expanded layout scored 43.4% pooled when both layouts trained within the same active-time budget.",
        ),
        body=markdown_file("reports/tla-scene-object-stats.md"),
        score=Score(table="plays", value="score", reference=0.5, unit="games"),
        clock="updates",
        evals=tuple(
            Curve(
                title=f"{comparison} seed {seed}",
                matches=tuple(
                    Matches(seating=seating_name(tag(comparison, seed), deal))
                    for deal in comparison_panel(comparison, deals)
                ),
            )
            for comparison in COMPARISONS
            for seed in SEEDS
        ),
        ml=ML,
        perf=PERF,
    )


def check_writer_scene(rows: PolicyRows) -> None:
    assert isinstance(rows, SceneRows)
    failed = tuple(
        index for index, scene in enumerate(rows.scenes) if scene.writer_graph_changed
    )
    if failed:
        raise UnadmittedPolicyRows(
            failed,
            "Scene v1 scoring requires the writer's node membership and joins",
        )


def read_scoring_checkpoint(ref: CheckpointRef) -> CheckpointInputs:
    inputs = read_checkpoint_inputs(ref)
    if isinstance(inputs.space, SceneSpace) and inputs.writer_revision == V1_REVISION:
        return replace(inputs, check_rows=check_writer_scene)
    return inputs


@cache
def scoring_policies(device: EvalTarget) -> PolicyCache:
    return PolicyCache(
        partial(load_with_precision, device=device),
        on_evict=partial(clear_backend_cache, device),
        read=read_scoring_checkpoint,
    )


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    return held_out_pairing(
        Deal.model_validate(match.config),
        corpus_path(),
        corpus_input().sha256,
        arena=ARENA,
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec, policies_for=scoring_policies)


@cache
def fdn_pools(path: Path) -> tuple[Pool, ...]:
    """Resolve the frozen FDN panel in playable pool order."""
    pools = read_playable_pools(path, FDN_CORPUS_SHA256, "held_out")[:128]
    if len(pools) != 128:
        raise ValueError(f"FDN requires 128 playable held-out pools, got {len(pools)}")
    return pools


def fdn_pairing_spec(match: Match[Deal]) -> PairingSpec:
    return filtered_pool_pairing(
        Deal.model_validate(match.config),
        fdn_pools(FDN_CORPUS),
        FDN_CORPUS_SHA256,
        arena=FDN_ARENA,
    )


def play_fdn_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    """Play zero-shot deals with the ordinary serving vocabulary binding."""
    play_deals(matches, emit, fdn_pairing_spec)
