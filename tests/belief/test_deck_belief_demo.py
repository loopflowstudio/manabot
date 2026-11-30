import math
from pathlib import Path

import pytest

from experiments.deck_belief import main
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids


def test_baselines_prints_held_out_table_and_closed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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
    (tmp_path / "pools.json").write_text(corpus.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))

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
