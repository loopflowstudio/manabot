"""Throughput CLI admission, managed match identity and receipt aggregation."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import os
from pathlib import Path
import pickle

from etude.eval.records import Environment, Match
from etude.eval.result import Emit
from etude.spec import Input
from pydantic import TypeAdapter
import pytest

from experiments import eval_throughput, tla_trophies
from experiments.eval_throughput import ManagedWave, managed_reports
from manabot.backends import inference
from manabot.eval import tla_trophy_deals
from manabot.eval.batch_play import BatchReport, MatchConfig, SpecFor
from manabot.pools import Pool
from manabot.sim.registration import EvalPrecision


@pytest.mark.parametrize("precision", ["float32", "bf16"])
def test_scheduled_match_keeps_its_key_across_worker_transports(
    tmp_path: Path, precision: EvalPrecision
) -> None:
    path = tmp_path / "policy"
    path.write_bytes(b"policy")
    ref = eval_throughput.checkpoint_ref(path, eval_throughput.ARENA)
    (match,) = eval_throughput.trophy_matches(ref, 1, precision)
    expected = Match(
        players=match.players,
        config=tla_trophies.held_out_deal(0, precision).model_dump(),
    )
    assert pickle.loads(pickle.dumps(match)).key == expected.key
    assert Match.model_validate_json(match.model_dump_json()).key == expected.key


def test_throughput_environment_hashes_its_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digest = "a" * 64
    standing = tla_trophy_deals.trophy_environment(digest)
    throughput = eval_throughput.throughput_environment(digest, "float32")
    callback = Path(eval_throughput.__file__).resolve()
    read_bytes = Path.read_bytes

    def edited_callback(path: Path) -> bytes:
        original = read_bytes(path)
        return original + b"\n# Edited callback\n" if path == callback else original

    monkeypatch.setattr(Path, "read_bytes", edited_callback)
    assert tla_trophy_deals.trophy_environment(digest) == standing
    edited = eval_throughput.throughput_environment(digest, "float32")
    assert edited.files != throughput.files
    assert edited.identity != throughput.identity


def test_managed_reports_fold_waves_by_worker(tmp_path: Path) -> None:
    folder = tmp_path / "workers"
    folder.mkdir()
    adapter = TypeAdapter(ManagedWave)
    first = BatchReport(2, 10, 8, 2, 3, (4, 8), 200)
    warm = BatchReport(1, 7, 7, 0, 2, (5,), 300)
    other = BatchReport(2, 10, 9, 1, 4, (3, 4), 100)
    for i, (worker, report) in enumerate((("0", first), ("0", warm), ("1", other))):
        wave = ManagedWave(worker, "mlx", report)
        (folder / f"{i}.json").write_bytes(adapter.dump_json(wave))

    device, reports = managed_reports(tmp_path, deals=5)
    assert device == "mlx"
    assert reports == [BatchReport(3, 17, 15, 2, 5, (4, 8, 5), 300), other]
    metrics = eval_throughput.vector_metrics(reports, games=20, seconds=18)
    assert metrics["workers"] == 2
    assert metrics["play_games_per_hour"] == pytest.approx(4800)
    assert metrics["policy_load_seconds"] == 2
    with pytest.raises(RuntimeError, match="all scheduled deals"):
        managed_reports(tmp_path, deals=6)


@pytest.mark.parametrize("scene", [False, True])
def test_managed_sweep_uses_the_same_pairings_as_local_runners(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scene: bool
) -> None:
    digest = "a" * 64
    pools = tuple(
        Pool(id=f"pool-{i}", cards={}, human_build={"Island": 40}, split="held_out")
        for i in range(2)
    )
    monkeypatch.setattr(tla_trophy_deals, "read_pools", lambda *args: pools)
    source = Input(
        name="pools.json", key=f"sha256/{digest}", sha256=digest, size_bytes=1
    )
    monkeypatch.setattr(eval_throughput, "corpus_input", lambda: source)
    monkeypatch.setenv("ETUDE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(
        inference,
        "read_metadata",
        lambda _: {
            **({"policy_input": "scene"} if scene else {}),
            "hypers": {"observation_hypers": {}, "agent_hypers": {}},
        },
    )
    monkeypatch.delenv("MANABOT_EVAL_DEVICE", raising=False)
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", "metal")
    monkeypatch.setattr(inference, "device_available", lambda _: True)
    path = tmp_path / "policy"
    path.write_bytes(b"policy")
    ref = eval_throughput.checkpoint_ref(path, eval_throughput.ARENA)
    matches = eval_throughput.trophy_matches(ref, 1, "bf16")
    local = eval_throughput.local_pairings(matches)

    def play(
        assigned: Sequence[Match],
        emit: Emit,
        spec_for: SpecFor[MatchConfig],
        **settings: int,
    ) -> BatchReport:
        [match] = assigned
        spec = spec_for(match)
        assert spec == local[match.key]
        assert spec.arena == eval_throughput.ARENA and spec.precision == "bf16"
        return BatchReport(1, 10, 8, 2, 3, (4, 8), 200)

    monkeypatch.setattr(eval_throughput, "play_deals", play)
    eval_throughput.play_sweep(matches, lambda match, result: None)
    assert managed_reports(tmp_path, deals=1)[0] == ("mps" if scene else "mlx")


@pytest.mark.parametrize("device", [None, "mps"])
def test_managed_sweep_routes_and_restores_overrides_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: eval_throughput.EvalTarget | None,
) -> None:
    slots_key = eval_throughput.SLOTS_ENV
    replay_key = eval_throughput.REPLAY_WORKERS_ENV
    monkeypatch.setenv(slots_key, "16")
    monkeypatch.delenv(replay_key, raising=False)
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setattr(eval_throughput, "verified_corpus_sha256", lambda _: "a" * 64)

    @contextmanager
    def failed_run(environment: Environment, **kwargs: object) -> Iterator[None]:
        assert environment.name == eval_throughput.ARENA
        assert environment == eval_throughput.throughput_environment(
            "a" * 64, "float32"
        )
        assert os.environ[slots_key] == "8"
        assert os.environ[replay_key] == "1"
        assert os.environ.get("MANABOT_EVAL_DEVICE") == device
        raise RuntimeError("Etude stopped")
        yield

    monkeypatch.setattr(eval_throughput, "evaluating", failed_run)
    with pytest.raises(RuntimeError, match="Etude stopped"):
        eval_throughput.run_managed(
            [],
            tmp_path,
            device=device,
            precision="float32",
            slots=8,
            replay_workers=1,
        )
    assert os.environ[slots_key] == "16"
    assert replay_key not in os.environ
    assert os.environ["MANABOT_EVAL_DEVICE"] == "cpu"


def test_managed_device_defaults_to_etude_lane_despite_ambient_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_throughput, "detect_accelerator", lambda: "metal")
    monkeypatch.setattr(inference, "mlx_available", lambda: True)
    monkeypatch.setenv("ETUDE_EVAL_DEVICE", "cpu")
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    assert eval_throughput.select_managed_device(None) == "mlx"


@pytest.mark.parametrize(
    ("detected", "device", "lane"),
    [
        ("metal", "cpu", "metal"),
        ("cuda", "mps", "cuda"),
        ("no accelerator detected", "cuda", "cpu"),
    ],
)
def test_managed_cli_rejects_a_device_outside_etudes_lane(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    detected: str,
    device: str,
    lane: str,
) -> None:
    out = tmp_path / "refused"
    monkeypatch.setattr(eval_throughput, "detect_accelerator", lambda: detected)
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_throughput",
            "--output-dir",
            str(out),
            "--runner",
            "managed",
            "--device",
            device,
        ],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert (
        f"--device {device} is outside Etude's {lane} lane" in capsys.readouterr().err
    )
    assert not out.exists()


def test_unsupported_explicit_precision_leaves_no_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "refused"
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setattr(
        "sys.argv",
        ["eval_throughput", "--output-dir", str(out), "--precision", "bf16"],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert "precision bf16 requires CUDA, MLX, or MPS" in capsys.readouterr().err
    assert not out.exists()


def test_unreadable_checkpoint_is_an_argument_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "refused"
    checkpoint = tmp_path / "policy.safetensors"
    checkpoint.write_bytes(b"not a policy")
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setattr(eval_throughput, "corpus_path", lambda: checkpoint)
    monkeypatch.setattr(eval_throughput, "verified_corpus_sha256", lambda deals: "")
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_throughput",
            "--output-dir",
            str(out),
            "--checkpoint",
            str(checkpoint),
        ],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert f"--checkpoint {checkpoint}:" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "flag",
    [
        ["--slots", "8"],
        ["--slots", str(eval_throughput.VECTOR_SLOTS)],
        ["--replay-workers", "1"],
        ["--replay-workers", str(eval_throughput.REPLAY_WORKERS)],
    ],
)
def test_scalar_runner_rejects_vector_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: list[str],
) -> None:
    out = tmp_path / "arm"
    argv = ["eval_throughput", "--output-dir", str(out), "--device", "cpu"]
    monkeypatch.setattr("sys.argv", [*argv, "--runner", "scalar", *flag])
    with pytest.raises(SystemExit):
        eval_throughput.main()
    assert "require a vector or managed runner" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("runner", "count", "message"),
    [
        ("scalar", 1, "--workers requires --runner vector"),
        ("managed", 2, "--workers requires --runner vector"),
        ("vector", 0, "--workers must be positive"),
        ("vector", -1, "--workers must be positive"),
    ],
)
def test_workers_are_positive_and_vector_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner: str,
    count: int,
    message: str,
) -> None:
    out = tmp_path / "arm"
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_throughput",
            "--output-dir",
            str(out),
            "--runner",
            runner,
            "--workers",
            str(count),
        ],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_vector_metrics_keep_parallel_stages_out_of_wall_time() -> None:
    first = BatchReport(
        matches=2,
        seconds=9,
        play_seconds=7,
        load_seconds=2,
        forward_seconds=5,
        forward_rows=(6, 4),
        process_peak_rss_bytes=200,
    )
    other = BatchReport(
        matches=1,
        seconds=12,
        play_seconds=8,
        load_seconds=4,
        forward_seconds=6,
        forward_rows=(4, 2),
        process_peak_rss_bytes=300,
    )

    single = eval_throughput.vector_metrics([first], games=8, seconds=10)
    assert single["workers"] == 1
    assert single["stage_seconds"] == {"forward": 5, "policy_load": 2, "other_arena": 3}
    assert single["play_games_per_hour"] == pytest.approx(28800 / 7)
    assert "worker_forward_seconds" not in single
    parallel = eval_throughput.vector_metrics([first, other], games=12, seconds=13)
    assert parallel["workers"] == 2
    assert parallel["play_games_per_hour"] == 5400
    assert parallel["worker_forward_seconds"] == 11
    assert parallel["policy_load_seconds"] == 4
    assert parallel["process_peak_rss_bytes"] == [200, 300]
    assert parallel["row_weighted_mean_rows"] == 4.5
    assert "stage_seconds" not in parallel
    assert "largest_stage" not in parallel
