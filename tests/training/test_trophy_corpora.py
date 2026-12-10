"""Every closed Limited set's frozen pools play in the installed engine."""

from pathlib import Path

import pytest

from manabot.pools import PoolCorpus
import managym
from scripts.cards.coverage import CLOSED_LIMITED_SETS
from scripts.cards.seventeen_lands import trophy_corpus_paths

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "code, path",
    [
        pytest.param(
            code,
            trophy_corpus_paths(code).pools,
            marks=pytest.mark.experiment_data(trophy_corpus_paths(code).pools),
            id=code,
        )
        for code in sorted(CLOSED_LIMITED_SETS)
    ],
)
def test_closed_set_pools_are_playable(code: str, path: str) -> None:
    corpus = PoolCorpus.model_validate_json((ROOT / path).read_bytes())
    unplayable = 0
    unsupported: set[str] = set()
    for pool in corpus.pools:
        missing = managym.unsupported_cards([*pool.cards, *pool.human_build])
        unplayable += bool(missing)
        unsupported.update(missing)
    assert not unplayable, (
        f"{code}: {unplayable}/{len(corpus.pools)} pools use unsupported cards: "
        f"{sorted(unsupported)}"
    )
