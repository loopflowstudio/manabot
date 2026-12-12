"""Check the offline estimators and exercise both probes and the Etude worker."""

from collections.abc import Iterator, Sequence
import json
from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.eval.records import Match, checkpoint_player
from etude.records import ArtifactRef
import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import save_checkpoint, save_policy
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.match import Match as EnvMatch
from manabot.env.observation import ObservationSpace
from manabot.eval.agents import PolicyCache
from manabot.eval.credit_assignment_probe import (
    CreditRows,
    TimingRoot,
    branch_credit,
    credit_error,
    filter_replay,
)
from manabot.eval.policy_games import Evaluate, GameOutcome, PolicyGame, Prepare, Visit
from manabot.eval.timing_drift import TimingDeal, play, timing_divergences
from manabot.infra.config import MatchConfig, ModelConfig
from manabot.infra.identity import file_sha256
from manabot.policy.cast_timing import CAST_TIMING_BUCKETS, cast_opportunities
from manabot.policy.inference import Evaluator
from manabot.policy.prepare import Prepared
from manabot.policy.returns import TrajectoryBoundaries
from manabot.policy.spans import ObservationSelection
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids
from manabot.scene.rows import SceneSpace
from manabot.sim.registration import EvalPrecision
import managym
from managym.enums import ActionEnum
from scripts.credit_assignment_probe import deck_populations, main
from tests.eval.policy_fixture import stub_evaluator


def test_credit_error_preserves_negative_unbiased_squared_bias() -> None:
    assert credit_error(np.array([-1.0, 1.0]), np.zeros(2), 0.0) == {
        "bias": 0.0,
        "bias_squared": -1.0,
        "variance": 2.0,
        "mse": 1.0,
    }


def test_branch_credit_drops_both_members_of_a_failed_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = EnvMatch(MatchConfig()).to_rust()
    engine = managym.Env(seed=5)
    engine.reset(setup)
    root = TimingRoot(
        "main1", engine.snapshot(), PolicyGame(setup, 5), 0.25, (0, 0, 0), 2, 4
    )

    def play_branches(
        _space: ObservationSpace,
        games: Sequence[PolicyGame],
        seeds: Sequence[int],
        _prepare: Prepare,
        _forward: Evaluate,
        _visit: Visit,
        *,
        max_steps: int,
        branches: Sequence[managym.SlotLoad],
    ) -> list[GameOutcome]:
        assert list(seeds) == [3, 3, 5, 5, 8, 8]
        assert len(games) == len(branches) == 6
        forced = []
        for start in branches:
            assert start.branch_root is not None
            assert start.branch_root[0].state_digest == root.snapshot.state_digest
            forced.append(start.branch_root[1].forced_first_action)
        assert forced == [2, 4, 2, 4, 2, 4]
        return [
            GameOutcome(root.seat),
            GameOutcome(1 - root.seat),
            GameOutcome(failure="capacity"),
            GameOutcome(root.seat),
            GameOutcome(),
            GameOutcome(root.seat),
        ]

    monkeypatch.setattr(
        "manabot.eval.credit_assignment_probe.play_policy_games", play_branches
    )
    paired, failures = branch_credit(
        ActorCritic(
            ObservationSpace(), ModelConfig(hidden_dim=8, num_attention_heads=2)
        ),
        root,
        [18, 21, 52],
        [3, 5, 8],
    )
    assert failures == {"capacity": 1, "dropped_pairs": 1}
    assert paired is not None
    np.testing.assert_array_equal(paired.outcomes, [[1, -1], [0, 1]])
    for advantages in paired.advantages.values():
        np.testing.assert_array_equal(advantages, paired.outcomes - 0.25)


def test_filter_replay_censors_at_cuts_and_decouples_actor_selection() -> None:
    rewards = np.array([[0], [0], [0], [0], [0], [1]], dtype=np.float32)
    values = np.array([[0], [0], [0.2], [0], [0], [0]], dtype=np.float32)
    dones = rewards == 1
    clocks = np.array(
        [[0, 1, 1], [0, 1, 1], [1, 5, 3], [1, 5, 3], [1, 5, 3], [1, 5, 3]]
    )[:, None]
    actions = np.array(
        [ActionEnum.PRIORITY_CAST_SPELL, ActionEnum.PRIORITY_PASS_PRIORITY] * 3
    )[:, None]
    credit = CreditRows(
        rewards,
        values,
        TrajectoryBoundaries(dones, np.array([[-1], [0], [-1], [-1], [-1], [-1]])),
        np.array([0.4], np.float32),
        clocks,
        actions,
    )
    replay = filter_replay(
        credit, [None, "main1", None, "main2", None, "opponent_turn"]
    )
    assert replay["rounds"] == 2
    assert replay["round_size_mean"] == 3
    assert replay["round_size_row_weighted"] == pytest.approx(10 / 3)
    assert replay["bootstrapped_tail_fraction"] == 0.5
    traces = replay["traces"]
    baseline = traces["decision-0.50"]
    assert baseline["advantage_scale"] == 1
    low = traces["own-turn-0.00"]
    assert "own-turn-0.10" in traces
    baseline_filter = baseline["filters"]["global"]
    low_decoupled = low["filters"]["decoupled"]
    low_global = low["filters"]["global"]
    assert low_decoupled["terminal_distance"]["censored"]["rows"] == 2
    assert low_decoupled["terminal_distance"]["terminal"]["rows"] == 1
    assert (
        low_decoupled["overall"]["retained"] == baseline_filter["overall"]["retained"]
    )
    assert (
        low_decoupled["cast_timing"]["main2"]["retained"]
        != low_global["cast_timing"]["main2"]["retained"]
    )
    assert low_decoupled["cast_timing"]["main2"]["advantage_mean"] == 1.0


def test_filter_replay_scales_on_decision_trace_kept_rows() -> None:
    rewards = np.array([0, 1, 0, 1, 0, 1, 0, -1], np.float32)[:, None]
    values = np.array([0.25, 0.75, -0.25, 0.5, 0, 0.25, -0.5, 0], np.float32)[:, None]
    credit = CreditRows(
        rewards,
        values,
        TrajectoryBoundaries.of_columns(rewards != 0),
        np.empty(0, np.float32),
        np.zeros((8, 1, 3), np.int64),
        np.full((8, 1), ActionEnum.PRIORITY_PASS_PRIORITY),
    )
    traces = filter_replay(credit, [None] * 8)["traces"]
    baseline = traces["decision-0.50"]
    own_turn = traces["own-turn-0.00"]

    # Decision-0.50 keeps rows 2 and 7, whose advantages are +1 and -1.
    # Own-turn gives those same rows +1.25 and -1.
    assert own_turn["filters"]["decoupled"]["overall"]["retained"] == 2
    assert own_turn["advantage_scale"] == pytest.approx(2 / 2.25)
    assert baseline["advantage_std"] == pytest.approx(
        np.std([0.625, 0.25, 1, 0.5, 0.625, 0.75, 0, -1])
    )
    assert own_turn["advantage_std"] == pytest.approx(
        np.std([0.75, 0.25, 1.25, 0.5, 1, 0.75, -0.5, -1])
    )
    assert own_turn["advantage_scale"] != pytest.approx(
        baseline["advantage_std"] / own_turn["advantage_std"]
    )


def test_directional_kl_and_cast_probability_use_only_legal_offers() -> None:
    parent = np.log([[0.5, 0.25, 0.25, 100]])
    fork = np.log([[0.1, 0.3, 0.6, 200]])
    result = timing_divergences(
        parent,
        fork,
        np.array([[True, True, True, False]]),
        np.array([[False, True, True, False]]),
    )
    assert result.fork_parent == pytest.approx(
        [0.1 * np.log(0.2) + 0.3 * np.log(1.2) + 0.6 * np.log(2.4)]
    )
    assert result.parent_fork == pytest.approx(
        [0.5 * np.log(5) + 0.25 * np.log(5 / 6) + 0.25 * np.log(5 / 12)]
    )
    assert result.cast_probability_delta == pytest.approx([0.4])


def save_test_policy(path: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    )
    save_checkpoint(agent, space, path, player_configs=None)
    return path


@pytest.fixture
def checkpoint(tmp_path: Path) -> Iterator[Path]:
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield save_test_policy(tmp_path / "policy.safetensors", 679)
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize(
    ("verb", "options"),
    [
        ("filter-replay", ["--streams", "2", "--transitions", "8"]),
        ("branch-probe", ["--roots", "3", "--rollouts", "2"]),
    ],
)
def test_probe_cli_writes_summary(
    verb: str,
    options: list[str],
    checkpoint: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / verb
    population = "elemental"
    if verb == "filter-replay":
        (decks,) = deck_populations("elemental")
        monkeypatch.setattr(
            "scripts.credit_assignment_probe.deck_populations",
            lambda _: [decks[:2], decks[2:]],
        )
        population = "tla-fdn"
    main(
        [
            verb,
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out),
            "--device",
            "cpu",
            "--population",
            population,
            *options,
        ]
    )
    output = json.loads((out / "summary.json").read_bytes())
    printed = capsys.readouterr().out
    assert output["checkpoint_sha256"] == file_sha256(checkpoint)
    assert "| own-turn-0.10 |" in printed
    if verb == "filter-replay":
        assert "| advantage_scale |" in printed
        baseline = output["traces"]["decision-0.50"]
        retained = baseline["filters"]["decoupled"]["overall"]["retained"]
        assert baseline["advantage_scale"] == (1.0 if retained else None)
        assert output["deck_group_sizes"] == [2, len(decks) - 2]
        assert output["rows"] == 16
        assert output["bootstrapped_tail_fraction"] == 1
    else:
        assert (
            output["roots_sampled"]
            == output["results"]["overall"]["roots_with_variance"]
            == 3
        )
        assert output["results"]["overall"]["paired_rollouts"] == 6
        assert all(
            output["results"][bucket]["roots"] == 1 for bucket in CAST_TIMING_BUCKETS
        )


def test_timing_callback_keeps_parent_rows_fixed_across_forks(
    checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = ["one", "two", "three"]
    held = held_out_ids(ids, 2)
    basics = ("Forest", "Island", "Mountain", "Plains", "Swamp")
    pools = []
    for name, key in zip(
        ids, ("elemental_ur", "elemental_bg", "elemental_wb"), strict=True
    ):
        player = managym.authored_deck_setup("elemental-world-v2", key)
        pools.append(
            Pool(
                id=name,
                cards={
                    card: count
                    for card, count in player.decklist.items()
                    if card not in basics
                },
                human_build=player.decklist,
                split="held_out" if name in held else "train",
            )
        )
    corpus = PoolCorpus(
        provenance=PoolProvenance(
            source_corpus_sha256="0" * 64,
            source_dump_sha256="0" * 64,
            url="fixture",
            attribution="fixture",
            license="fixture",
            held_out_count=2,
            basic_lands=basics,
            human_build_indexes=dict.fromkeys(ids, 0),
        ),
        pools=tuple(pools),
    )
    corpus_path = tmp_path / "pools.json"
    corpus_path.write_text(corpus.model_dump_json())
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    deal = TimingDeal(
        corpus="fixture.json",
        input_name=corpus_path.name,
        corpus_sha256=file_sha256(corpus_path),
        first=0,
        second=1,
        seed=125,
        precision="float32",
    )

    # Use two checkpoint receipts with real input bindings and controlled logits.
    other = save_test_policy(tmp_path / "fork.safetensors", 680)

    def ref(path: Path) -> CheckpointRef:
        return CheckpointRef(
            address=f"fixture/{path.stem}",
            artifact=ArtifactRef(
                uri=path.as_uri(),
                sha256=file_sha256(path),
                size_bytes=path.stat().st_size,
            ),
        )

    def load(ref: CheckpointRef, precision: EvalPrecision) -> Evaluator:
        def logits(prepared: Prepared[np.ndarray]) -> np.ndarray:
            indexes = np.arange(prepared.legal.shape[1], dtype=np.float32)
            values = indexes if ref.key.endswith("/fork") else -indexes
            return np.broadcast_to(values, prepared.legal.shape)

        return stub_evaluator(ref, precision, logits)

    policies = PolicyCache(load)
    monkeypatch.setattr(
        "manabot.eval.timing_drift.resident_policies", lambda _target: policies
    )
    parent, fork = checkpoint_player(ref(checkpoint)), checkpoint_player(ref(other))
    identical = play(Match[TimingDeal](config=deal, players=(parent, parent))).tables[
        "timing_kl"
    ][0]
    changed = play(Match[TimingDeal](config=deal, players=(fork, parent))).tables[
        "timing_kl"
    ][0]
    assert identical["seat"] == changed["seat"] == 0
    for bucket in CAST_TIMING_BUCKETS:
        assert identical[f"{bucket}_rows"] == changed[f"{bucket}_rows"] > 0
        assert (
            identical[f"{bucket}_kl_sum"] == identical[f"{bucket}_reverse_kl_sum"] == 0
        )
        assert identical[f"{bucket}_cast_delta_sum"] == 0
        assert changed[f"{bucket}_kl_sum"] > 0
        assert changed[f"{bucket}_reverse_kl_sum"] > 0


def save_test_scene_policy(path: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    space = SceneSpace()
    agent = ScenePolicy(
        width=16,
        heads=2,
        depth=2,
        encoder="transformer",
        card_frames=False,
        program_depth=2,
        mlp_mult=2,
        backbone="rmsnorm_swiglu",
        space=space,
    )
    save_policy(agent, space, path, player_configs=None)
    return path


def test_scene_cast_opportunities_match_v11_on_live_game() -> None:
    setup = EnvMatch(
        MatchConfig.authored("elemental-world-v2", "elemental_ur", "elemental_bg")
    ).to_rust()
    env = managym.Env(seed=42)
    obs, _ = env.reset(setup)
    v11_space = ObservationSpace()
    scene_space = SceneSpace()
    seen_buckets: set[str] = set()
    rng = np.random.default_rng(42)
    for _ in range(400):
        v11_rows = ObservationSelection.from_batch(
            v11_space,
            managym.encode_observation_batch(
                [obs],
                v11_space.layout,
                action_overflow=v11_space.config.action_overflow,
            ),
        )
        scene_rows = scene_space.encode(env)
        v11_choices = list(cast_opportunities(v11_rows))
        scene_choices = list(cast_opportunities(scene_rows))
        assert len(scene_choices) == len(v11_choices)
        for v11_choice, scene_choice in zip(v11_choices, scene_choices, strict=True):
            assert scene_choice.bucket == v11_choice.bucket
            np.testing.assert_array_equal(scene_choice.casts, v11_choice.casts)
            np.testing.assert_array_equal(scene_choice.passes, v11_choice.passes)
            seen_buckets.add(scene_choice.bucket)
        action = int(rng.integers(env.action_count()))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset(setup)
    assert "main1" in seen_buckets


@pytest.mark.parametrize(
    ("verb", "options"),
    [
        ("filter-replay", ["--streams", "2", "--transitions", "8"]),
        ("branch-probe", ["--roots", "3", "--rollouts", "2"]),
    ],
)
def test_scene_probe_cli_writes_summary(
    verb: str,
    options: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = save_test_scene_policy(tmp_path / "scene.safetensors", 765)
    out = tmp_path / verb
    main(
        [
            verb,
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(out),
            "--device",
            "cpu",
            "--population",
            "elemental",
            *options,
        ]
    )
    output = json.loads((out / "summary.json").read_bytes())
    printed = capsys.readouterr().out
    assert output["checkpoint_sha256"] == file_sha256(ckpt)
    assert "| own-turn-0.10 |" in printed
    if verb == "filter-replay":
        assert output["batch_closure"] == "complete-games"
        assert output["bootstrapped_tail_fraction"] == 0
    else:
        assert (
            output["roots_sampled"]
            == output["results"]["overall"]["roots_with_variance"]
            == 3
        )
        assert output["results"]["overall"]["paired_rollouts"] == 6


def test_scene_timing_callback_keeps_parent_rows_fixed_across_forks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = ["one", "two", "three"]
    held = held_out_ids(ids, 2)
    basics = ("Forest", "Island", "Mountain", "Plains", "Swamp")
    pools = []
    for name, key in zip(
        ids, ("elemental_ur", "elemental_bg", "elemental_wb"), strict=True
    ):
        player = managym.authored_deck_setup("elemental-world-v2", key)
        pools.append(
            Pool(
                id=name,
                cards={
                    card: count
                    for card, count in player.decklist.items()
                    if card not in basics
                },
                human_build=player.decklist,
                split="held_out" if name in held else "train",
            )
        )
    corpus = PoolCorpus(
        provenance=PoolProvenance(
            source_corpus_sha256="0" * 64,
            source_dump_sha256="0" * 64,
            url="fixture",
            attribution="fixture",
            license="fixture",
            held_out_count=2,
            basic_lands=basics,
            human_build_indexes=dict.fromkeys(ids, 0),
        ),
        pools=tuple(pools),
    )
    corpus_path = tmp_path / "pools.json"
    corpus_path.write_text(corpus.model_dump_json())
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    deal = TimingDeal(
        corpus="fixture.json",
        input_name=corpus_path.name,
        corpus_sha256=file_sha256(corpus_path),
        first=0,
        second=1,
        seed=125,
        precision="float32",
    )
    parent_path = save_test_scene_policy(tmp_path / "parent.safetensors", 765)
    fork_path = save_test_scene_policy(tmp_path / "fork.safetensors", 766)

    def ref(path: Path) -> CheckpointRef:
        return CheckpointRef(
            address=f"fixture/{path.stem}",
            artifact=ArtifactRef(
                uri=path.as_uri(),
                sha256=file_sha256(path),
                size_bytes=path.stat().st_size,
            ),
        )

    parent, fork = (
        checkpoint_player(ref(parent_path)),
        checkpoint_player(ref(fork_path)),
    )
    identical = play(Match[TimingDeal](config=deal, players=(parent, parent))).tables[
        "timing_kl"
    ][0]
    changed = play(Match[TimingDeal](config=deal, players=(fork, parent))).tables[
        "timing_kl"
    ][0]
    assert identical["seat"] == changed["seat"] == 0
    total_rows = sum(identical[f"{bucket}_rows"] for bucket in CAST_TIMING_BUCKETS)
    assert total_rows > 0
    for bucket in CAST_TIMING_BUCKETS:
        assert identical[f"{bucket}_rows"] == changed[f"{bucket}_rows"]
        assert identical[f"{bucket}_kl_sum"] == pytest.approx(0.0, abs=1e-6)
        assert identical[f"{bucket}_reverse_kl_sum"] == pytest.approx(0.0, abs=1e-6)
        assert identical[f"{bucket}_cast_delta_sum"] == pytest.approx(0.0, abs=1e-6)
        if changed[f"{bucket}_rows"] > 0:
            assert changed[f"{bucket}_kl_sum"] > 0
            assert changed[f"{bucket}_reverse_kl_sum"] > 0
