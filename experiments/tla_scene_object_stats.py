"""Train matched Scene policies and replay their deck-disjoint TLA comparisons."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import cache, partial
import os
from pathlib import Path
from typing import Any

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
from etude.report import Curve, Matches, Report, Score
import numpy as np

from experiments import tla_frontier as frontier
from experiments.tla_scene_parity import CONTROLS
from manabot.eval.agent_loader import (
    EvalTarget,
    Logits,
    clear_backend_cache,
    load_with_precision,
    torch_model_logits,
    validate_eval_precision,
)
from manabot.eval.agents import (
    PolicyCache,
    UnadmittedPolicyRows,
    read_checkpoint_inputs,
)
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.checkpoint import read_metadata
from manabot.policy.prepare import Prepared
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path, deck, read_pools
from manabot.scene.checkpoint import (
    SceneCheckpoint,
    SceneVocabulary,
    bind_scene_checkpoint,
)
from manabot.scene.evaluation import SceneSpec, read_scene_input
from manabot.scene.input import Vocabulary, Word, prepare_rows, program_vocabulary
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.sim.registration import EvalPrecision
from manabot.training.panels import ML, PERF
import managym

ARENA = "tla-scene-object-stats"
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
        checkpoint_every=50,
        checkpoint_weights="raw",
        unreadable_threshold=0.01,
    )
    medium = TrainingJob(
        name=V2,
        train=frontier.train_input_comparison,
        config=config,
        smoke=config.model_copy(
            update={"device": "cpu", "updates": 1, "workers": 2, "streams": 2}
        ),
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
        medium.model_copy(update={"name": V1, "revision": V1_REVISION}),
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


# compatibility: remove in 0.4.0 (scene-v1-layout)
@cache
def v1_vocabulary() -> tuple[Word, Vocabulary]:
    current = program_vocabulary()
    object_kind = next(
        kind
        for kind, fields in current.column_kinds.items()
        if fields[0].name == "zone"
    )
    return object_kind, replace(
        current,
        column_kinds=current.column_kinds
        | {object_kind: current.column_kinds[object_kind][:20]},
        columns=current.columns | {object_kind: current.columns[object_kind][:20]},
    )


# compatibility: remove in 0.4.0 (scene-v1-layout)
def v1_rows(rows: SceneRows) -> SceneRows:
    """Reconstruct the writer's columns after checking graph membership and joins."""
    kind, vocabulary = v1_vocabulary()
    fields = [column.name for column in vocabulary.column_kinds[kind]]
    current = [column.name for column in program_vocabulary().column_kinds[kind]]
    outside = current.index("outside")
    zone, power, toughness = map(fields.index, ("zone", "power", "toughness"))
    battlefield = int(managym.ZoneEnum.BATTLEFIELD) + 1

    def objects(nodes: np.ndarray) -> np.ndarray:
        return (nodes["kind"] == kind[0]) & (nodes["value"] == kind[1])

    def repack(batch: PackedScenes) -> PackedScenes:
        nodes = batch.nodes.copy()
        cards = objects(nodes)
        source = nodes["value_start"].copy()
        widths = nodes["value_end"] - source
        widths[cards] = len(fields)
        ends = np.cumsum(widths, dtype=np.int32)
        starts = ends - widths
        values = batch.values[
            np.arange(widths.sum()) + np.repeat(source - starts, widths)
        ]
        off_board = starts[cards & (batch.values[source + zone] != battlefield)]
        values[off_board + power] = 0
        values[off_board + toughness] = 0
        nodes["value_start"], nodes["value_end"] = starts, ends
        return replace(batch, nodes=nodes, values=values)

    failed = []
    for index, scene in enumerate(rows.scenes):
        starts = scene.nodes["value_start"][objects(scene.nodes)]
        if (
            scene.bounds["joins_remembered_library"]
            or (scene.batch.values[starts + outside] != 0).any()
        ):
            failed.append(index)
    if failed:
        raise UnadmittedPolicyRows(
            tuple(failed),
            "Scene v1 scoring requires the writer's node membership and joins",
        )

    batches: dict[int, PackedScenes] = {}
    selections = []
    for scene in rows.scenes:
        key = id(scene.batch)
        if key not in batches:
            batches[key] = repack(scene.batch)
        selections.append(replace(scene, batch=batches[key]))
    return SceneRows(tuple(selections), rows.action_capacity)


# compatibility: remove in 0.4.0 (scene-v1-layout)
@dataclass(frozen=True)
class SceneV1Spec(SceneSpec):
    def prepare(self, rows: SceneRows) -> Prepared[np.ndarray]:
        _, vocabulary = v1_vocabulary()
        return prepare_rows(
            v1_rows(rows), vocabulary, encoder=self.model.encoder, prepare_cards=False
        )


# compatibility: remove in 0.4.0 (scene-v1-layout)
def read_scoring_scene(
    path: Path,
    record: Mapping[str, Any],
) -> tuple[SceneCheckpoint, SceneSpec]:
    if (record.get("source") or {}).get("commit") != V1_REVISION:
        return read_scene_input(path, record)
    _, vocabulary = v1_vocabulary()
    checkpoint = bind_scene_checkpoint(
        path, record, SceneVocabulary.from_vocabulary(vocabulary).columns
    )
    return checkpoint, SceneV1Spec(checkpoint.model, checkpoint.space)


# compatibility: remove in 0.4.0 (scene-v1-layout)
def load_scoring_policy(
    ref: CheckpointRef, precision: EvalPrecision, *, device: EvalTarget
) -> Logits:
    record = read_metadata(ref.path)
    if (
        record.get("policy_input") != "scene"
        or (record.get("source") or {}).get("commit") != V1_REVISION
    ):
        return load_with_precision(ref, precision, device=device)
    import torch

    from manabot.backends.torch.checkpoint import restore_scene_policy

    if device == "mlx":
        raise ValueError("Scene checkpoints require Torch and cannot use MLX")
    validate_eval_precision(device, precision)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    checkpoint, _ = read_scoring_scene(ref.path, record)
    _, vocabulary = v1_vocabulary()
    model = restore_scene_policy(checkpoint, vocabulary=vocabulary).to(device)
    logits = torch_model_logits(model, precision, torch.device(device))

    def forward(batch: Prepared[np.ndarray]) -> np.ndarray:
        return np.where(batch.legal, logits(batch), -np.inf)

    return forward


# compatibility: remove in 0.4.0 (scene-v1-layout)
@cache
def scoring_policies(device: EvalTarget) -> PolicyCache:
    return PolicyCache(
        partial(load_scoring_policy, device=device),
        on_evict=partial(clear_backend_cache, device),
        read=partial(read_checkpoint_inputs, read_scene=read_scoring_scene),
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
