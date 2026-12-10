"""Unit tests for zero-17Lands Limited deck synthesis and 9-set pool registry."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from manabot.pools import PoolCorpus
from manabot.recipes.limited_pools import (
    ALL_POPULATIONS,
    CORPORA,
    DEAL_SEEDS,
    REAL_POPULATIONS,
    SYNTHETIC_POPULATIONS,
    corpus_input,
    limited_format,
)
from manabot.recipes.limited_synthesis import (
    GUILDS,
    SynthesisConfig,
    evaluate_corpus_quality,
    run_heuristic_smoke,
    synthesize_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_population_registry_covers_all_nine_sets_and_unique_seeds() -> None:
    assert REAL_POPULATIONS == ("FDN", "VOW", "FRA", "TLA")
    assert SYNTHETIC_POPULATIONS == ("FIN", "MSH", "SPM", "TMT", "HOB")
    assert ALL_POPULATIONS == (*REAL_POPULATIONS, *SYNTHETIC_POPULATIONS)
    assert set(CORPORA) == set(ALL_POPULATIONS)
    assert set(DEAL_SEEDS) == set(ALL_POPULATIONS)
    assert len(set(DEAL_SEEDS.values())) == len(ALL_POPULATIONS)
    for pop in REAL_POPULATIONS:
        spec = corpus_input(pop)
        assert len(spec.sha256) == 64
        assert spec.size_bytes > 0


@pytest.mark.parametrize("set_code", ("fin", "msh", "spm", "tmt", "hob"))
def test_limited_format_admits_all_five_zero_17lands_sets(set_code: str) -> None:
    fmt = limited_format(set_code)
    assert int(fmt.cards.sum()) >= 180
    assert int(fmt.basics.sum()) == 5


@pytest.mark.parametrize("set_code", ("hob", "msh", "fin"))
def test_synthesizer_is_deterministic_and_satisfies_pool_and_deck_invariants(
    set_code: str,
) -> None:
    cfg = SynthesisConfig(set_code=set_code, seed=42, count=120, held_out_count=20)
    first = synthesize_corpus(cfg)
    second = synthesize_corpus(cfg)
    assert first.digest == second.digest

    # Round-trip through JSON validation.
    reloaded = PoolCorpus.model_validate_json(first.model_dump_json())
    assert reloaded.digest == first.digest

    quality = evaluate_corpus_quality(reloaded, set_code)
    assert quality.total_pools == 120
    assert quality.train_pools == 100
    assert quality.held_out_pools == 20
    assert quality.legality_issues == 0
    assert quality.unsupported_pools == 0
    assert quality.min_deck_size == 40
    assert quality.max_deck_size == 40
    assert quality.exact_40_rate == 1.0
    assert quality.in_16_18_land_rate == 1.0
    assert quality.uncastable_spell_decks == 0
    assert set(quality.guild_counts_train) == set(GUILDS)
    assert quality.min_guild_train >= 1
    assert 0.45 <= quality.creature_share_of_spells <= 0.75
    assert 2.2 <= quality.mean_mv <= 3.6


def test_synthesized_decks_play_clean_cpu_heuristic_smoke_and_replay() -> None:
    corpus = synthesize_corpus(
        SynthesisConfig(set_code="hob", seed=99, count=40, held_out_count=10)
    )
    smoke = run_heuristic_smoke(corpus, "hob", deals=2, seed=1234, replay_sample=2)
    assert smoke.games == 4
    assert smoke.completed == 4
    assert smoke.engine_errors == 0
    assert smoke.truncations == 0
    assert smoke.replay_checked == 2
    assert smoke.replay_passed == 2
    assert smoke.mean_turns >= 4.0


def test_limited_synthesis_and_pools_import_without_torch() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        class BlockTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] == "torch":
                    raise AssertionError("Torch import: " + fullname)

        sys.meta_path.insert(0, BlockTorch())
        importlib.import_module("manabot.recipes.limited_pools")
        importlib.import_module("manabot.recipes.limited_synthesis")
        assert "torch" not in sys.modules
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
