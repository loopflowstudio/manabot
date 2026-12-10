"""Standing TLA deals bind the scoring environment, corpus positions and worker receipts."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from etude.eval.query import statsdb
from etude.eval.records import (
    Benchmark,
    Match,
)
from etude.eval.result import Result, Tables
from etude.eval.tournament import evaluating
import pytest

from experiments import eval_throughput, tla_trial_template, tla_trophies
from manabot.data import DataFile, DataManifest
from manabot.eval import agents, batch_play, tla_control, tla_trophy_deals
from manabot.eval.agent_loader import EvalTarget
from manabot.eval.agents import PolicyCache
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import Deal
from manabot.eval.vector import ForwardTiming
from manabot.infra.provenance import process_fingerprints
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids
from manabot.recipes import tla_trophy_pools
from manabot.recipes.tla_trophy_cohort import (
    MEDIUM,
    cohort,
)
from tests.eval.tla_trial_fixture import (
    COMPARISON,
    EXPERIMENT,
    candidate,
    schedule,
    trial_state,
    trial_training,
)


def test_evaluation_environment_hashes_playing_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = trial_state(candidate(cohort(COMPARISON).medium[0], end=100))

    def scorer_identity() -> tuple[str, str]:
        heuristic = tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version=COMPARISON
        )[0]
        assert isinstance(heuristic.tournament, Benchmark)
        match = schedule(heuristic, state)[0].match
        return heuristic.tournament.environment.identity, match.key

    environment, match_key = scorer_identity()
    read_bytes = Path.read_bytes
    changed_source: Path

    def changed_bytes(path: Path) -> bytes:
        original = read_bytes(path)
        return original + b"\n# Edited source\n" if path == changed_source else original

    monkeypatch.setattr(Path, "read_bytes", changed_bytes)
    root = tla_trophy_pools.ROOT
    for source in (
        "manabot/recipes/tla_trophy_cohort.py",
        "manabot/eval/tla_control.py",
        "manabot/eval/card_schedule.py",
        "manabot/backends/README.md",
        "manabot/scene/collection.py",
    ):
        changed_source = root / source
        assert scorer_identity() == (environment, match_key), source
    for source in (
        "manabot/backends/torch/facts.py",
        "manabot/backends/torch/shared_effects.py",
        "manabot/recipes/tla_trophy_pools.py",
        "manabot/scene/input.py",
        "manabot/eval/tla_trophy_deals.py",
        "manabot/eval/vector.py",
        "manabot/eval/pairing.py",
        "manabot/eval/card_metrics.py",
        "manabot/semantic/learning.py",
        "content/semantic/current/learning_schema.json",
        "content/semantic/current/setups.json",
        "managym/src/flow/game.rs",
        "managym/state/src/lib.rs",
    ):
        changed_source = root / source
        changed_environment, changed_key = scorer_identity()
        assert changed_environment != environment, source
        assert changed_key == match_key, source


def test_evaluation_environment_binds_the_loaded_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tla_trophy_pools.corpus_input()
    original = tla_trophy_deals.trophy_environment(corpus.sha256)
    monkeypatch.setattr(
        tla_trophy_deals.managym, "world_identity", lambda: {"card_digest": "0" * 64}
    )
    changed = tla_trophy_deals.trophy_environment(corpus.sha256)
    assert changed.files == original.files
    assert changed.identity != original.identity


def test_scorer_source_paths_match_in_the_etude_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracked = {
        path.relative_to(tla_trophy_deals.ROOT)
        for path in tla_trophy_deals.scoring_sources()
    }
    for relative in tracked:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(tla_trophy_deals, "ROOT", tmp_path)
    archived = {
        path.relative_to(tmp_path) for path in tla_trophy_deals.scoring_sources()
    }
    assert archived == tracked


@pytest.mark.parametrize("delivered", [False, True], ids=["checkout", "delivered"])
def test_worker_keeps_corpus_positions_and_records_the_selected_policy_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivered: bool
) -> None:
    ids = ("a", "b", "c", "d", "e")
    basics = ("Island", "Mountain", "Plains", "Forest", "Swamp")
    held_out = held_out_ids(ids, 4)
    corpus = PoolCorpus(
        pools=tuple(
            Pool(
                id=pool_id,
                cards={},
                human_build={basic: 40},
                split="held_out" if pool_id in held_out else "train",
            )
            for pool_id, basic in zip(ids, basics, strict=True)
        ),
        provenance=PoolProvenance(
            source_corpus_sha256="0" * 64,
            source_dump_sha256="0" * 64,
            url="",
            attribution="",
            license="",
            held_out_count=len(held_out),
            basic_lands=basics,
            human_build_indexes=dict.fromkeys(ids, 0),
        ),
    )
    data = corpus.model_dump_json().encode()
    digest = sha256(data).hexdigest()
    manifest = DataManifest(
        store="r2://fixture",
        files={tla_trophy_pools.POOLS: DataFile(sha256=digest, bytes=len(data))},
    )
    monkeypatch.setattr(tla_trophy_pools, "load_manifest", lambda: manifest)
    if delivered:
        monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("ETUDE_INPUTS_DIR", raising=False)
        monkeypatch.setattr(tla_trophy_pools, "ROOT", tmp_path)
    path = tla_trophy_pools.corpus_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    reordered = corpus.model_copy(update={"pools": corpus.pools[::-1]})
    path.write_text(reordered.model_dump_json())

    state = trial_state(candidate(cohort(COMPARISON).medium[0], end=100))
    job = tla_trial_template.eval_jobs(state)[0]
    assert isinstance(job.tournament, Benchmark)
    scheduled = tuple(
        Match[Deal].model_validate(call.match) for call in schedule(job, state)
    )
    other = next(m for m in scheduled if m.config == tla_trophy_deals.held_out_deal(0))
    match = next(m for m in scheduled if m.config == tla_trophy_deals.held_out_deal(1))
    pools = tuple(pool for pool in corpus.pools if pool.id in held_out)
    expected_pair = tla_trophy_deals.filtered_pool_pairing(
        match.config, pools, digest, arena=tla_trophy_deals.ARENA
    )
    key = match.key
    earlier_card = next(iter(pools[other.config.first].human_build))
    selected = pools[match.config.first]
    selected_card = next(iter(selected.human_build))
    unsupported: set[str] = set()
    checked: set[str] = set()

    def unsupported_cards(names: list[str]) -> list[str]:
        checked.update(names)
        return sorted(unsupported.intersection(names))

    monkeypatch.setattr(
        tla_trophy_pools.managym, "unsupported_cards", unsupported_cards
    )
    target: EvalTarget = "cpu"
    caches = {"cpu": agents.policy_cache("cpu"), "mlx": agents.policy_cache("mlx")}
    # Scoring is injected, so the scheduled remote refs need no delivery.
    monkeypatch.setattr(batch_play, "match_checkpoints", lambda _: ())
    monkeypatch.setattr(batch_play, "select_device", lambda _device, **_: target)
    monkeypatch.setattr(agents, "_worker_policies", caches.__getitem__)
    played: list[str] = []

    def score(
        batch: Sequence[tuple[Match[Deal], PairingSpec]],
        *,
        policies: PolicyCache,
        slots: int,
        replay_workers: int,
        output_dir: Path | None,
        timing: ForwardTiming,
    ) -> Iterator[tuple[Match[Deal], Result | Exception]]:
        assert policies is caches[target]
        for scheduled, spec in batch:
            if scheduled.key == key:
                assert spec == expected_pair
            played.append(scheduled.key)
            yield scheduled, Result(tables={"plays": [{"seat": 0, "score": 0.8}]})

    monkeypatch.setattr(batch_play, "play_pairings", score)
    outcomes: dict[str, Tables | Result | Exception] = {}

    def collect(scheduled: Match[Deal], result: Tables | Result | Exception) -> None:
        outcomes[scheduled.key] = result

    with pytest.raises(ValueError, match="TLA trophy corpus SHA-256 mismatch"):
        tla_trophy_deals.play_batch([match], collect)
    with pytest.raises(ValueError, match="TLA trophy corpus SHA-256 mismatch"):
        eval_throughput.local_pairings([match])
    with pytest.raises(ValueError, match="TLA trophy corpus SHA-256 mismatch"):
        eval_throughput.verified_corpus_sha256(2)
    assert not outcomes and not played and not checked
    path.write_bytes(data)

    for field, position in (("first", -1), ("second", len(pools))):
        invalid = match.config.model_copy(update={field: position})
        with pytest.raises(ValueError, match=f"held-out pool position {position}"):
            tla_trophy_deals.held_out_pairing(invalid, path, digest)

    unsupported.add(selected_card)
    tla_trophy_deals.play_batch([match, other], collect)
    error = outcomes[key]
    assert isinstance(error, ValueError)
    assert str(error) == f"pool {selected.id} has unsupported cards: {selected_card}"
    assert isinstance(outcomes[other.key], Result)
    assert played == [other.key]
    with pytest.raises(ValueError, match=f"pool {selected.id} has unsupported cards"):
        eval_throughput.local_pairings([match])

    fingerprints = process_fingerprints()
    for target, backend, device in (("cpu", "torch", "cpu"), ("mlx", "mlx", "mps")):
        unsupported.clear()
        if target == "cpu":
            unsupported.add(earlier_card)
        assert eval_throughput.verified_corpus_sha256(2) == digest
        assert eval_throughput.local_pairings([match])[key] == replace(
            expected_pair, arena=eval_throughput.ARENA
        )
        checked.clear()
        directory = tmp_path / target
        with evaluating(
            job.tournament.environment,
            experiment=EXPERIMENT,
            matches=(match,),
            lines=state.lines,
            directory=directory,
        ) as active:
            tla_trophy_deals.play_batch([match], active.store)

        with statsdb(EXPERIMENT, directory) as db:
            row = db.execute("select match, execution from matches").fetchone()
        assert row is not None
        recorded_match, recorded_execution = row
        assert recorded_match == key
        assert json.loads(recorded_execution) == {
            **fingerprints,
            "backend": backend,
            "device": device,
            "precision": expected_pair.precision,
        }
        assert checked == {
            *pools[match.config.first].human_build,
            *pools[match.config.second].human_build,
        }

    assert played == [other.key, key, key]


@pytest.mark.experiment_data(tla_trophy_pools.POOLS)
def test_pinned_corpus_keeps_the_existing_192_deal_schedule() -> None:
    path = tla_trophy_pools.ROOT / tla_trophy_pools.POOLS
    digest = tla_trophy_pools.corpus_input().sha256
    pools = tla_trophy_pools.read_pools(path, digest, "held_out")
    previous = tla_trophy_pools.read_playable_pools(path, digest, "held_out")
    assert len(pools) == len(previous) == 873
    for index in range(192):
        deal = tla_trophy_deals.held_out_deal(index)
        pairing = tla_trophy_deals.held_out_pairing(deal, path, digest)
        frozen = tla_trophies.filtered_pool_pairing(deal, previous, digest)
        assert pairing == replace(frozen, arena=tla_trophy_deals.ARENA)
        assert pairing.matchup.entries == (
            previous[deal.first].id,
            previous[deal.second].id,
        )
