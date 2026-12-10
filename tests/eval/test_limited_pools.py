"""The shared Limited registry: manifest identity, formats and split readers."""

from hashlib import sha256
from pathlib import Path

from etude.spec import Input
import pytest

from experiments import deck_schedule_eval
from manabot.pools import Pool, PoolCorpus, PoolProvenance, held_out_ids
from manabot.recipes import limited_pools
from manabot.recipes.limited_pools import POPULATIONS, SPECS
import managym


def test_every_population_is_pinned_by_the_manifest() -> None:
    assert tuple(SPECS) == POPULATIONS
    inputs = [limited_pools.corpus_input(p) for p in POPULATIONS]
    assert len({i.sha256 for i in inputs}) == len(POPULATIONS)
    assert len({i.name for i in inputs}) == len(POPULATIONS)


def test_scheduled_populations_keep_their_frozen_inputs() -> None:
    for population in deck_schedule_eval.POPULATIONS:
        assert limited_pools.corpus_input(
            population
        ) == deck_schedule_eval.corpus_input(population)
        assert limited_pools.corpus_path(population) == deck_schedule_eval.corpus_path(
            population
        )


@pytest.mark.parametrize("population", POPULATIONS)
def test_every_format_admits_basics(population: limited_pools.Population) -> None:
    fmt = limited_pools.limited_format(population)
    assert fmt.issues({"Island": 40}, pool=managym.CardPool({})) == []


@pytest.mark.parametrize("population", ["MSH", "SPM"])
def test_uncollated_formats_admit_bonus_sheet_cards(
    population: limited_pools.Population,
) -> None:
    own = {c["registry_name"] for c in managym.set_cards([population.lower()])}
    bonus = next(
        c["registry_name"]
        for c in managym.set_cards(["mar"])
        if c["registry_name"] not in own
        and c["kind"] == "card"
        and c["eligibility"] == "eligible"
    )
    fmt = limited_pools.limited_format(population)
    pool = managym.CardPool({bonus: 1})
    assert fmt.issues({bonus: 1, "Island": 39}, pool=pool) == []


def test_readers_keep_split_positions_and_filter_unsupported_pools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = ("a", "b", "c", "d")
    held_out = held_out_ids(ids, 2)
    unsupported = sorted(held_out)[0]
    corpus = PoolCorpus(
        provenance=PoolProvenance(
            source_corpus_sha256="a" * 64,
            source_dump_sha256="b" * 64,
            url="https://example.invalid",
            attribution="test",
            license="test",
            held_out_count=2,
            basic_lands=("Island",),
            human_build_indexes={i: 0 for i in ids},
        ),
        pools=tuple(
            Pool(
                id=i,
                cards={"Not A Card" if i == unsupported else "Llanowar Elves": 2},
                human_build={"Island": 40},
                split="held_out" if i in held_out else "train",
            )
            for i in ids
        ),
    )
    payload = corpus.model_dump_json().encode()
    (tmp_path / "hob_pools.json").write_bytes(payload)
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))

    def pinned(digest: str) -> None:
        fixture = Input(
            name="hob_pools.json",
            key=f"sha256/{digest}",
            sha256=digest,
            size_bytes=len(payload),
            uri=(tmp_path / "hob_pools.json").as_uri(),
        )
        monkeypatch.setattr(limited_pools, "corpus_input", lambda _: fixture)

    pinned(sha256(payload).hexdigest())
    whole = limited_pools.read_population_pools("HOB", "held_out")
    assert [p.id for p in whole] == [i for i in ids if i in held_out]
    playable = limited_pools.playable_population_pools("HOB", "held_out")
    assert [p.id for p in playable] == [p.id for p in whole if p.id != unsupported]
    pinned("0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        limited_pools.read_population_pools("HOB", "train")
