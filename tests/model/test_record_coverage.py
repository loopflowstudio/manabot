"""The catalog record vocabulary covers what real games emit (bounded sweep).

`uv run python -m manabot.verify.record_coverage --games 200` reruns the full
sweep before long catalog training.
"""

import pytest
import torch

from manabot.backends import resolve
from manabot.verify import record_coverage
import managym

# Enough games to deal every eligible card once (two decks of 12 spells each).
_GAMES = record_coverage.games_to_deal_every_card()
_GAMES_PER_CASE = 4


def test_sweep_deals_every_eligible_card() -> None:
    dealt = {
        card
        for seats in record_coverage._decks(_GAMES, seed=0)
        for deck in seats
        for card in deck
    }
    assert dealt == set(record_coverage._eligible_spells())


@pytest.mark.parametrize("start_game", range(0, _GAMES, _GAMES_PER_CASE))
def test_every_id_random_games_emit_has_a_catalog_row(start_game: int) -> None:
    torch.set_num_threads(1)
    report = record_coverage.coverage_sweep(
        min(_GAMES_PER_CASE, _GAMES - start_game),
        seed=0,
        backend=resolve("torch"),
        start_game=start_game,
    )
    assert report.fact_rows > 0


def test_a_record_name_missing_from_the_vocabulary_fails_the_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    names = managym.record_vocabulary()
    monkeypatch.setattr(
        managym,
        "record_vocabulary",
        lambda: [n for n in names if not n[1].startswith("Modification::")],
    )
    with pytest.raises(ValueError, match="outside the catalog record vocabulary"):
        # Names are looked up per effect row, and a few deals may emit none.
        record_coverage.coverage_sweep(
            3 * _GAMES_PER_CASE, seed=0, backend=resolve("torch")
        )


def test_a_runtime_token_missing_from_the_vocabulary_fails_the_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    tokens = managym.runtime_tokens()
    name = "effect execution"
    monkeypatch.setattr(
        managym,
        "runtime_tokens",
        lambda: [token for token in tokens if token[1] != name],
    )
    value = managym.catalog_token_value(name)
    with pytest.raises(ValueError, match=rf"missing keys: .*\(6, 0x{value:08x}\)"):
        record_coverage.coverage_sweep(
            _GAMES_PER_CASE, seed=0, backend=resolve("torch")
        )


def test_elemental_execution_ids_have_catalog_rows() -> None:
    torch.set_num_threads(1)
    report = record_coverage.coverage_sweep(
        4, seed=1000, decks="elemental", backend=resolve("torch")
    )
    assert report.decisions > 0 and report.fact_rows > 0 and report.effect_rows > 0
