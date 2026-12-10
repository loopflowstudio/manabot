from collections.abc import Iterator, Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.inference import load_evaluator
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace
from manabot.eval import value_lens
from manabot.eval.policy_games import (
    DecisionWave,
    Evaluate,
    GameOutcome,
    PolicyGame,
    Prepare,
    Visit,
)
from manabot.eval.value_lens import (
    RootPack,
    RootRolloutResult,
    ValueLensRoot,
    capture_stratified_roots,
    load_root_pack,
    run_split_half_rollouts,
    save_root_pack,
    score_critic_on_roots,
    summarize_value_lens,
)
from manabot.infra.config import MatchConfig, ModelConfig
from manabot.policy.inference import PolicyEvaluator, V11Policy
import managym
from scripts.run_value_lens import main


def _root(**props: object) -> ValueLensRoot:
    return ValueLensRoot.model_validate(
        {
            "replay": "synthetic",
            "match": MatchConfig(),
            "seat": 1,
            "progress": 0.9,
            "full_turn": 6,
            "hand": (4, 1),
            "creatures": (0, 2),
            **props,
        }
    )


def test_pilot_selection_preserves_unbiased_split_half_gap() -> None:
    # Exact enumeration for an honestly calibrated root with p=1/4. A
    # multiset weights independent Bernoulli draws without Monte Carlo error.
    draws = (0, 0, 0, 1)
    root = _root()
    results = [
        RootRolloutResult(root=root, pilot=(p1, p2), half_a=(a,), half_b=(b,))
        for p1, p2, a, b in product(draws, repeat=4)
    ]
    predictions = np.full(len(results), 0.25)
    slices = summarize_value_lens(predictions, results).slices
    for key in (
        "contested (15-85%)",
        "contested midgame (T2-7)",
        "contested late (T6+)",
    ):
        assert slices[key].n == 96
        assert slices[key].gap_mse == pytest.approx(0)
        assert slices[key].irreducible_var == pytest.approx(0.25 * 0.75)
    assert slices["decile_9"].n == 256
    assert slices["opponent hand 0-1 (T2-7)"].n == 256
    assert slices["behind board + ahead hand (T2-7)"].n == 256
    # Selecting contested roots with the scoring draws instead selects only
    # disagreement and would make the same estimator report a negative gap.
    naive = [r for r in results if r.half_a != r.half_b]
    bad = summarize_value_lens(np.full(len(naive), 0.25), naive).slices["overall"]
    assert bad.gap_mse == pytest.approx(-0.1875)
    assert bad.gap_rmse_pp == 0
    # Bias squared stays the same for any finite number of independent draws.
    for half in (1, 2):
        samples = tuple(product(draws, repeat=half))
        repeated = [
            RootRolloutResult(root=root, pilot=(0, 1), half_a=a, half_b=b)
            for a, b in product(samples, repeat=2)
        ]
        miscalibrated = summarize_value_lens(
            np.full(len(repeated), 0.5),
            repeated,
        ).slices["overall"]
        assert miscalibrated.gap_mse == pytest.approx(0.25**2)
        assert miscalibrated.bias_pp == pytest.approx(-25)


def test_draw_is_not_censoring_and_empty_halves_are_excluded() -> None:
    root = _root(full_turn=8, progress=1.0)
    draw = RootRolloutResult(
        root=root, pilot=(None, 0.5), half_a=(0.5, None), half_b=(0.5,)
    )
    failed = draw.model_copy(update={"half_b": (None,)})
    missing_pilot = draw.model_copy(update={"pilot": (None, None)})
    report = summarize_value_lens(
        np.array([0.5, 0.5, 0.5, np.nan]), [draw, failed, missing_pilot, draw]
    )
    assert report.failed_scoring_rollouts == 5
    assert report.failed_pilot_rollouts == 5
    assert report.critic_reads == 3
    overall = report.slices["overall"]
    assert overall.n == 2
    assert overall.irreducible_var == overall.gap_mse == 0
    late = report.slices["contested late (T6+)"]
    assert late.n == 1 and np.isnan(late.gap_mse_se)
    assert report.slices["decile_9"].n == 2
    empty = report.slices["contested midgame (T2-7)"]
    assert empty.n == 0 and np.isnan(empty.gap_mse)
    assert np.isnan(empty.gap_mse_se)
    assert np.isnan(overall.corr)


def test_contested_before_late_uses_turn_bounds_and_root_level_gap_error() -> None:
    results = [
        RootRolloutResult(
            root=_root(full_turn=turn), pilot=pilot, half_a=(0, 0), half_b=half_b
        )
        for turn, pilot, half_b in (
            (1, (0, 1), (0, 0)),
            (2, (0, 1), (1, 1)),
            (4, (0, 1), (0, 1)),
            (5, (0, 1), (0, 0)),
            (5, (1, 1), (0, 0)),
            (6, (0, 1), (0, 0)),
        )
    ]
    slices = summarize_value_lens(np.full(len(results), 0.5), results).slices
    before_late = slices["contested before late (T2-5)"]
    assert before_late.n == 3
    assert slices["contested midgame (T2-7)"].n == 4
    assert slices["contested late (T6+)"].n == 1
    # The three root products are -1/4, 0, 1/4, with sample SD 1/4.
    assert before_late.gap_mse == 0
    assert before_late.gap_mse_se == pytest.approx(0.25 / np.sqrt(3))


@pytest.fixture
def checkpoint(tmp_path: Path) -> Iterator[Path]:
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(788)
            space = ObservationSpace()
            agent = ActorCritic(
                space,
                ModelConfig(
                    hidden_dim=8,
                    num_attention_heads=2,
                    attention_on=False,
                    value_kind="categorical_wdl",
                ),
            )
            path = tmp_path / "policy.safetensors"
            save_checkpoint(agent, space, path, player_configs=_game(0).setup)
        yield path
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def evaluator(checkpoint: Path) -> PolicyEvaluator[V11Policy]:
    return load_evaluator(checkpoint, "float32", device="cpu")


def _game(seed: int) -> PolicyGame:
    deck = managym.Deck({"Mountain": 8, "Gray Ogre": 8})
    return PolicyGame(
        managym.GameSetup([deck.player(), deck.player()], decklists="closed"), seed
    )


def test_capture_replays_the_actual_stratified_decisions(
    evaluator: PolicyEvaluator[V11Policy],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digests: dict[int, list[str]] = {}
    play = value_lens.play_policy_games

    def track(
        vector: managym.VectorEnv,
        wave: DecisionWave,
    ) -> None:
        slots = set(wave.slots.tolist())
        seeds = vector.current_game_seeds()
        for slot, digest in enumerate(
            vector.state_digests([i in slots for i in range(len(seeds))])
        ):
            if digest is not None:
                digests.setdefault(seeds[slot], []).append(digest)

    def record(
        space: ObservationSpace,
        games: Sequence[PolicyGame],
        seeds: Sequence[int],
        prepare: Prepare,
        forward: Evaluate,
        visit: Visit,
        *,
        max_steps: int,
        censor_game_errors: bool = False,
    ) -> list[GameOutcome]:

        def both(vector: managym.VectorEnv, wave: DecisionWave) -> None:
            track(vector, wave)
            visit(vector, wave)

        return play(
            space,
            games,
            seeds,
            prepare,
            forward,
            both,
            max_steps=max_steps,
            censor_game_errors=censor_game_errors,
        )

    monkeypatch.setattr(value_lens, "play_policy_games", record)
    roots, failures = capture_stratified_roots(
        evaluator,
        [_game(seed) for seed in range(120, 124)],
        count=4,
        streams=4,
        rng=np.random.default_rng(788),
        max_steps=360,
    )
    assert len(roots) == 4 and not failures
    for decile, root in enumerate(roots):
        assert int(root.progress * 10) == decile
        snapshot = root.restore()
        trace = digests[snapshot.seed]
        index = round(root.progress * (len(trace) - 1))
        assert snapshot.state_digest == trace[index]
        assert snapshot.acting_player == root.seat
        assert (snapshot.metadata().turn + 1) // 2 == root.full_turn
    monkeypatch.setattr(value_lens, "play_policy_games", play)
    results = run_split_half_rollouts(
        evaluator,
        roots,
        pilot=2,
        half=2,
        streams=4,
        seed=788,
        max_steps=360,
    )
    assert all(len(r.pilot) == len(r.half_a) == len(r.half_b) == 2 for r in results)
    path = tmp_path / "root-pack.json"
    pack = RootPack(parent_sha256="a" * 64, seed=788, max_steps=360, roots=results)
    save_root_pack(path, pack)
    with pytest.raises(FileExistsError):
        save_root_pack(path, pack.model_copy(update={"parent_sha256": "b" * 64}))
    loaded = load_root_pack(path)
    assert loaded == pack
    before = score_critic_on_roots(evaluator, roots, streams=4)
    after = score_critic_on_roots(evaluator, [r.root for r in loaded.roots], streams=4)
    assert np.isfinite(before).all()
    np.testing.assert_array_equal(before, after)
    assert summarize_value_lens(after, loaded.roots).slices["overall"].n == 4


def test_rollout_seeds_are_distinct_and_scoring_seeds_survive_pilot_omission(
    evaluator: PolicyEvaluator[V11Policy],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = value_lens._capture_root(evaluator, _game(788), (), 0)
    shuffle_seeds: list[int] = []
    policy_seeds: list[int] = []
    native_options = managym.RestoreOptions

    class Options:
        @staticmethod
        def shuffle_libraries(
            seed: int, *, enable_decision_memory: bool
        ) -> managym.RestoreOptions:
            shuffle_seeds.append(seed)
            return native_options.shuffle_libraries(
                seed, enable_decision_memory=enable_decision_memory
            )

    def settle(
        _space: ObservationSpace,
        games: Sequence[PolicyGame],
        seeds: Sequence[int],
        *_: object,
        **kwargs: object,
    ) -> list[GameOutcome]:
        policy_seeds.extend(seeds)
        assert len(kwargs["branches"]) == len(games)
        return [
            GameOutcome(failure="step_limit"),
            *[GameOutcome(winner=root.seat)] * (len(games) - 1),
        ]

    monkeypatch.setattr(managym, "RestoreOptions", Options)
    monkeypatch.setattr(value_lens, "play_policy_games", settle)
    (parent,) = run_split_half_rollouts(
        evaluator, [root], pilot=2, half=2, streams=6, seed=41
    )
    assert parent.pilot == (None, 1)
    assert parent.half_a == parent.half_b == (1, 1)
    assert len(set(shuffle_seeds + policy_seeds)) == 12
    expected = (shuffle_seeds[2:], policy_seeds[2:])
    shuffle_seeds.clear()
    policy_seeds.clear()
    (candidate,) = run_split_half_rollouts(
        evaluator, [root], pilot=0, half=2, streams=3, seed=41
    )
    assert not candidate.pilot
    assert (shuffle_seeds, policy_seeds) == expected


def test_capture_and_score_cli_keeps_the_parent_pilot(
    checkpoint: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache = tmp_path / "lens"
    main(
        [
            "capture",
            "--checkpoint",
            str(checkpoint),
            "--match",
            "gray-ogre",
            "--games",
            "2",
            "--roots",
            "2",
            "--streams",
            "2",
            "--pilot",
            "2",
            "--half",
            "1",
            "--out-dir",
            str(cache),
        ]
    )
    capture = capsys.readouterr().out
    artifact = cache / "root-pack.json"
    assert "Captured 2/2 roots" in capture
    # A pack is what every candidate is compared on, so capture never replaces one.
    with pytest.raises(SystemExit):
        main(["capture", "--checkpoint", str(checkpoint), "--out-dir", str(cache)])
    assert "already holds a root pack" in capsys.readouterr().err
    assert "| gap_mse | gap_mse_se | gap_rmse_pp |" in capture
    assert "| contested before late (T2-5) |" in capture
    original = artifact.read_bytes()
    main(["score", "--cache", str(cache), "--checkpoint", str(checkpoint)])
    score = capsys.readouterr().out
    assert capture.split("| slice", 1)[1] == score.split("| slice", 1)[1]
    main(
        [
            "score",
            "--cache",
            str(cache),
            "--checkpoint",
            str(checkpoint),
            "--self-rollouts",
        ]
    )
    candidate = capsys.readouterr().out
    assert "Scoring continuations: candidate" in candidate
    assert "0/4 pilot" in candidate
    assert artifact.read_bytes() == original


def test_censor_game_errors_records_failure_instead_of_raising(
    evaluator: PolicyEvaluator[V11Policy],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_vector = managym.VectorEnv

    class FailingVector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._inner = real_vector(*args, **kwargs)

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def get_last_info(self) -> list[dict[str, object]]:
            infos = [dict(row) for row in self._inner.get_last_info()]
            infos[0]["game_error"] = "empty non-terminal action space: Waterbend"
            return infos

    monkeypatch.setattr(managym, "VectorEnv", FailingVector)
    with pytest.raises(RuntimeError, match="Waterbend"):
        value_lens.play_policy_games(
            evaluator.policy.observation_space,
            [_game(788)],
            [788],
            evaluator.prepare,
            evaluator.forward,
            lambda _v, _w: None,
            max_steps=4,
        )
    (outcome,) = value_lens.play_policy_games(
        evaluator.policy.observation_space,
        [_game(788)],
        [788],
        evaluator.prepare,
        evaluator.forward,
        lambda _v, _w: None,
        max_steps=4,
        censor_game_errors=True,
    )
    assert outcome == GameOutcome(failure="game_error")
