"""Committed pool card lists agree with the frozen pool corpora they name."""

import json
from pathlib import Path

import pytest

from manabot.infra.identity import file_sha256
from manabot.pools import PoolCorpus
from scripts.cards.refresh_trophy_corpus import distinct_pool_cards
from scripts.cards.seventeen_lands import trophy_corpus_paths, trophy_pool_cards_path

ROOT = Path(__file__).resolve().parents[2]
RECORDED = sorted(
    path.stem for path in (ROOT / trophy_pool_cards_path("x")).parent.glob("*.json")
)


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            code,
            marks=pytest.mark.experiment_data(trophy_corpus_paths(code).pools),
            id=code,
        )
        for code in RECORDED
    ],
)
def test_pool_card_list_matches_frozen_pools(code: str) -> None:
    pools = ROOT / trophy_corpus_paths(code).pools
    record = json.loads((ROOT / trophy_pool_cards_path(code)).read_bytes())
    assert record == {
        "cards": distinct_pool_cards(PoolCorpus.read(pools)),
        "pools_sha256": file_sha256(pools),
    }
