from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import json
import math
from pathlib import Path

import pytest

from experiments import deck_belief
from experiments.deck_belief import main
from manabot.belief.deck_belief import DeckBelief, Format, UniformDeckBelief
from manabot.belief.deck_data import DeckSnapshotBatchPolicy
from manabot.belief.state import ViewerHistory
from manabot.infra.identity import file_sha256
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids
from manabot.sim.search.deck_worlds import ClosedFlatMCScores
import managym


@pytest.fixture
def tiny_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    basics = ("Island", "Mountain", "Plains")
    ids = ("a", "b", "c")
    held_out = held_out_ids(ids, 1)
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
            held_out_count=1,
            basic_lands=basics,
            human_build_indexes=dict.fromkeys(ids, 0),
        ),
    )
    path = tmp_path / "pools.json"
    path.write_text(corpus.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))
    return path


def test_baselines_prints_held_out_table_and_closed_root(
    tiny_corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["baselines"])

    output = capsys.readouterr().out
    heading, columns, *rows = output.split("\n\nClosed TLA root", 1)[0].splitlines()
    assert heading == "Held-out nats per draw (2 train, 1 held out)"
    assert columns.split() == ["Known", "Uniform", "EM", "(1)", "EM", "(64)"]
    assert [int(row.split()[0]) for row in rows] == [0, 4, 8, 12, 16, 20, 28]
    assert all(
        len(row.split()) == 4 and all(math.isfinite(float(n)) for n in row.split()[1:])
        for row in rows
    )
    assert "Known opponent main-deck cards: 1 Plains" in output
    assert output.count("ESS 3.00 | 0 infeasible | 0 exhausted") == 3
    assert output.count("nonland copies by color") == 9
    assert (
        output.count("Cast Fire Nation Cadets:") == output.count("Pass priority:") == 3
    )


def test_demo_compares_seed_zero_arms_to_the_open_root(
    tiny_corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def learners(
        fmt: Format, corpus_digest: str, *, seeds: tuple[int, ...]
    ) -> tuple[dict[str, list[UniformDeckBelief]], dict[str, object]]:
        assert seeds == (0,)
        assert corpus_digest == file_sha256(tiny_corpus)
        return {
            name: [UniformDeckBelief(fmt)]
            for name in ("uniform", "trajectory", "mix", "uniform-frozen")
        }, {}

    search = deck_belief.closed_flat_mc_scores

    def score_closed(
        game: managym.Env,
        belief: DeckBelief,
        history: ViewerHistory,
        *,
        decks: int,
        rollouts: int,
        seed: int,
    ) -> ClosedFlatMCScores:
        assert (decks, rollouts, seed) == (3, 4, 23)
        assert not game.known_decklist(history.viewer).complete
        return search(game, belief, history, decks=decks, rollouts=rollouts, seed=seed)

    monkeypatch.setattr(deck_belief, "learned_arms", learners)
    monkeypatch.setattr(deck_belief, "closed_flat_mc_scores", score_closed)
    main(["demo", "--seed", "23"])

    output = capsys.readouterr().out
    closed, ceiling = output.strip().split("\n\nOpen-decklist ceiling | ")
    root, *arms = closed.split("\n\n")
    assert "Known opponent main-deck cards: 1 Plains" in root
    assert [arm.split(" | ", 1)[0] for arm in arms] == [
        "Uniform",
        "EM (64)",
        "uniform@0",
        "trajectory@0",
        "mix@0",
        "uniform-frozen@0",
    ]
    actions = ["Cast Fire Nation Cadets", "Pass priority"]
    for arm in arms:
        assert "ESS 3.00 | 0 infeasible | 0 exhausted | 24 rollouts" in arm
        assert arm.count("nonland copies by color") == 3
        assert [line.strip().split(":")[0] for line in arm.splitlines()[-2:]] == actions

    open_game, obs = deck_belief.authored_root("open")
    assert open_game.known_decklist(obs.agent.player_index).complete
    scores, simulations, caps = open_game.flat_mc_scores(3, 4, 23)
    assert ceiling.splitlines() == [
        f"{simulations} rollouts, {caps} capped",
        *(
            f"  {action}: {score:.3f}"
            for action, score in zip(actions, scores, strict=True)
        ),
    ]


def test_score_writes_paired_surfaces(
    tiny_corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tiny_corpus.parent
    monkeypatch.setattr(deck_belief, "SNAPSHOTS", root / "snapshots.jsonl.gz")
    (root / "collection.json").write_text(
        json.dumps({"corpus_digest": file_sha256(tiny_corpus)}), encoding="utf-8"
    )

    def learners(
        fmt: Format, corpus_digest: str, *, seeds: tuple[int, ...]
    ) -> tuple[dict[str, list[UniformDeckBelief]], dict[str, object]]:
        assert seeds == (0, 1, 2)
        assert corpus_digest == file_sha256(tiny_corpus)
        return {"uniform": [UniformDeckBelief(fmt) for _ in seeds]}, {}

    @contextmanager
    def trained_policy() -> Iterator[DeckSnapshotBatchPolicy]:
        heuristic = managym.Heuristic(max_actions=64)

        def act_batch(observations: Sequence[managym.Observation]) -> list[int]:
            return [heuristic.select_action(obs) for obs in observations]

        yield act_batch

    monkeypatch.setattr(deck_belief, "learned_arms", learners)
    monkeypatch.setattr(deck_belief, "w64_snapshot_policy", trained_policy)
    out = root / "scores.json"
    main(["score", "--out", str(out)])

    scores = json.loads(out.read_text(encoding="utf-8"))
    surfaces = scores["surfaces"]
    assert scores["held_out_pools"] == 1
    assert set(surfaces) == {"uniform", "heuristic", "w64"}
    synthetic = surfaces["uniform"]
    cell = synthetic["buckets"]["12"]
    assert (cell["states"], cell["pools"], cell["residual_cards"]) == (1, 1, 28)
    learned = cell["arms"]["uniform"]
    assert len(learned["by_seed"]) == 3
    assert math.isfinite(learned["nats_per_draw"])
    assert learned["multiset_nll"] == pytest.approx(28 * learned["nats_per_draw"])
    delta = learned["nats_per_draw"] - cell["arms"]["EM (64)"]["nats_per_draw"]
    assert learned["vs_em"]["ci95"] == pytest.approx([delta, delta])
    quality = synthetic["calibration"]["12"]["uniform"]
    assert quality["samples_per_root"] == 128
    assert sum(quality["deck_statistics"]["basics"]["rank_histogram"]) == 1
    for name in ("heuristic", "w64"):
        result = surfaces[name]
        assert result["collection"]["pools"] == 1
        assert result["collection"]["errors"] == result["collection"]["capped"] == 0
        assert result["pooled"]["states"] > 0
        worlds = result["feasibility"]["uniform"]
        assert 1 <= worlds["roots"] <= 4
        assert worlds["proposals"] == 16 * worlds["roots"]
