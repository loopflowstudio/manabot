"""The TLA scorer admits the writer's Scene layout and isolates invalid deals."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from etude.checkpoints import CheckpointRecord, CheckpointRef
from etude.eval.records import CheckpointPlayer, Match, checkpoint_player
from etude.eval.result import Result, Tables
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.records import ArtifactRef
from etude.report import Curve, Matches
import pytest
import torch

from experiments import tla_scene_object_stats as scorer
from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.decision_settings import DecisionSettings
from manabot.eval.agents import UnadmittedPolicyRows, read_checkpoint_inputs
from manabot.eval.pairing import PairingSpec, play_pairing
from manabot.eval.tla_trophy_deals import Deal, held_out_deal, trophy_heuristic
from manabot.infra.identity import file_sha256
from manabot.infra.provenance import runtime_fingerprints
from manabot.policy.checkpoint import (
    read_safetensors,
    write_safetensors,
)
from manabot.scene.rows import SceneSpace
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.matchup import DeckMatchup
from manabot.verify.scene_modes import choose
from manabot.verify.text_observation import priority_root
import managym
from managym._managym import _scene
from managym.experience_projection import definition_names
from tests.fixtures.scene_nodes import columns, resolve


def test_tla_schedule_preserves_deal_seeds_and_uses_earlier_checkpoint() -> None:
    experiment = "tla_scene_object_stats"
    runs = []
    for seed in scorer.SEEDS:
        for job, last_seconds in ((scorer.V1, 382.0), (scorer.V2, 403.0)):
            job_run = f"{job}@{seed}"
            checkpoints = Checkpoints(
                CheckpointRecord(
                    run=job_run,
                    experiment=experiment,
                    ordinal=ordinal,
                    at={"updates": update, "training_seconds": seconds},
                    artifact=ArtifactRef(
                        uri=f"r2://manabot/jobs/{experiment}/{job_run}/{update}.safetensors",
                        sha256="a" * 64,
                        size_bytes=1,
                    ),
                )
                for ordinal, (update, seconds) in enumerate(
                    ((50, 50.0), (350, 350.0), (400, last_seconds)), start=1
                )
            )
            runs.append(
                replace(
                    TrainingRunSummary.queued(job_run, experiment, job, seed),
                    state="finished",
                    checkpoints=checkpoints,
                )
            )
    state = ExperimentState(experiment, runs=tuple(runs))
    deals = tuple(held_out_deal(index) for index in scorer.PANEL)
    seatings = scorer.comparison_seatings(state, deals)
    counts = Counter(label for seating in seatings for label in seating.tags)
    assert counts == {
        f"{comparison}-{seed}": 16 if comparison == "v2-own-u50" else 64
        for seed in scorer.SEEDS
        for comparison in scorer.COMPARISONS
    }
    curves = scorer.report().evals
    for curve, (comparison, seed) in zip(
        curves,
        (
            (comparison, seed)
            for comparison in scorer.COMPARISONS
            for seed in scorer.SEEDS
        ),
        strict=True,
    ):
        assert isinstance(curve, Curve)
        assert curve.title == f"{comparison} seed {seed}"
        assert (
            tuple(
                Matches(seating=seating.name)
                for seating in seatings
                if seating.tags == (f"{comparison}-{seed}",)
            )
            == curve.matches
        )
    timed = [
        seating for seating in seatings if seating.tags == ("v2-v1-equal-time-60903",)
    ]
    assert [seating.config for seating in timed] == list(deals)
    (match,) = timed[0].matches()
    assert match.index == 0 and match.games == 1
    candidate, control = match.players
    assert isinstance(candidate, CheckpointPlayer) and isinstance(
        control, CheckpointPlayer
    )
    assert candidate.checkpoint.at["updates"] == 350
    assert control.checkpoint.at["updates"] == 400
    assert Deal.model_validate(match.config) == deals[0]


def v1_checkpoint(path: Path) -> CheckpointRef:
    space = SceneSpace(DecisionSettings(max_actions=64, action_overflow="first-legal"))
    with torch.random.fork_rng():
        torch.manual_seed(609)
        policy = ScenePolicy(16, 2, depth=1, space=space)
    BACKEND.save_policy(policy, space, path, player_configs=None)
    arrays, metadata = read_safetensors(path)
    source = json.loads(metadata["source"])
    source["commit"] = scorer.V1_REVISION
    metadata["source"] = json.dumps(source)
    write_safetensors(path, arrays, metadata)
    return CheckpointRef(
        experiment="fixture",
        job="scene-v1",
        seed=609,
        name="weights",
        at={"updates": 0},
        artifact=ArtifactRef(
            uri=path.as_uri(),
            sha256=file_sha256(path),
            size_bytes=path.stat().st_size,
        ),
    )


def test_tla_scorer_isolates_unsupported_v1_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path))
    ref = v1_checkpoint(tmp_path / "v1.safetensors")
    inputs = read_checkpoint_inputs(ref)
    assert isinstance(inputs.space, SceneSpace) and not inputs.space.card_frames
    _, space = BACKEND.load_policy(ref.path)
    assert space == inputs.space

    combat = managym.Deck({"Mountain": 17, "Gray Ogre": 23})
    learn = managym.Deck({"Island": 17, "Pop Quiz": 23}, {"It'll Quench Ya!": 1})

    def spec(match: Match[Deal]) -> PairingSpec:
        deal = Deal.model_validate(match.config)
        return PairingSpec(
            DeckMatchup(
                population_sha256="a" * 64,
                entries=("first", "second"),
                lists=(combat, combat if deal.seed == 0 else learn),
                decklists="closed",
            ),
            609,
            "cross",
            120,
            scorer.ARENA,
        )

    player = checkpoint_player(ref)
    matches = [
        Match(
            players=(player, trophy_heuristic(HEURISTIC_VERSION)),
            config=Deal(first=0, second=1, seed=seed),
            games=4,
        )
        for seed in (0, 1)
    ]
    good, outside = matches
    policies = scorer.scoring_policies("cpu")
    scalar = play_pairing(good, spec(good), policies=policies)
    with pytest.raises(
        ValueError, match="UnadmittedPolicyRows: .*node membership and joins"
    ):
        play_pairing(outside, spec(outside), policies=policies)

    monkeypatch.setattr(scorer, "pairing_spec", spec)
    results: dict[str, Tables | Result | Exception] = {}

    def emit(match: Match[Deal], result: Tables | Result | Exception) -> None:
        results[match.key] = result

    scorer.play_batch(matches, emit)
    assert isinstance(results[outside.key], UnadmittedPolicyRows)
    vector = results[good.key]
    assert isinstance(vector, Result), vector
    assert all(row["valid"] for row in vector.tables["plays"])
    assert scalar.tables["plays"] == vector.tables["plays"]
    assert len(scalar.blobs) == len(vector.blobs) == 4


def test_tla_scoring_keeps_frozen_scene_registration_abi() -> None:
    # The opponent registration enters the arena key used for policy seeds.
    frozen = "55a0852ec9fb1d2c50a27bbd1b89b25a31ae2cf4ad72e254cd1e61be2582b928"
    for card_frames in (False, True):
        runtime = runtime_fingerprints(
            observation_space=SceneSpace(card_frames=card_frames)
        )
        assert runtime["observation_abi_sha256"] == frozen


def test_remembered_library_rank_preserves_unrelated_stacking() -> None:
    env = priority_root(
        ("Gray Ogre", "Gray Ogre", "Gray Ogre"),
        ("Mazemind Tome", "Island"),
    )
    choose(env, "Mazemind Tome")
    resolve(env)
    choose(env, "on top")
    scene = _scene(env)
    names = definition_names(env)
    hand = int(managym.ZoneEnum.HAND) + 1
    hand_counts = [
        node.count
        for index, node in enumerate(scene.nodes)
        if names.get(node.definition) == "Gray Ogre"
        and columns(scene, index)["zone"] == hand
        and columns(scene, index)["viewer_owns"]
    ]
    assert hand_counts == [3.0]
    library = int(managym.ZoneEnum.LIBRARY) + 1
    rows = (columns(scene, index) for index in range(len(scene.nodes)))
    assert any(row.get("zone") == library and row["rank"] == 1 for row in rows)
