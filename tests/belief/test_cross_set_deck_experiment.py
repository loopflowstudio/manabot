from decimal import Decimal

import numpy as np
import pytest

from experiments.cross_set_deck_belief import (
    CORPUS_PATHS,
    SEEDS,
    Population,
    arm_names,
    fold_splits,
    profile_kmeans_nmi,
    report,
    training_jobs,
)
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_data import DeckExample
from manabot.data import load_manifest
import managym


def test_jobs_bundle_the_four_fits_without_multiplying_rental_caps() -> None:
    tla, rotate = training_jobs(revision="main")
    assert (tla.name, rotate.name) == ("e0-tla", "e0-rotate")
    assert tla.config.targets == ("tla",)
    assert rotate.config.targets == ("fdn", "vow", "fra")
    assert all(
        arm_names(target) == ("format", "b1", "b2", "target-native")
        for target in rotate.config.targets
    )
    assert {"color", "aux-only", "b1-residual", "b2-residual"} <= set(arm_names("tla"))
    manifest = load_manifest()
    for job, hours in zip((tla, rotate), (2.0, 2.5), strict=True):
        plain = job.plain()
        assert job.config.seeds == SEEDS == (0, 1, 2, 3)
        assert job.seeds == (0,)
        assert job.max_usd == Decimal("1.50")
        assert job.max_hours == hours
        assert job.config.threads == job.config.workers == 1
        assert job.config.device == "cuda"
        assert job.smoke is not None
        assert job.smoke.smoke and job.smoke.device == "cpu"
        assert job.smoke.steps == 20 and job.smoke.seeds == (0,)
        assert plain.smoke is not None
        assert {var.name: var.value for var in plain.environment} == {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        assert len(plain.inputs) == len(CORPUS_PATHS)
        for given, (name, path) in zip(plain.inputs, CORPUS_PATHS.items(), strict=True):
            entry = manifest.files[path]
            assert given.name == f"{name}_pools.json"
            assert given.sha256 == entry.sha256
            assert given.size_bytes == entry.bytes
            assert given.key == f"sha256/{entry.sha256}"
    panels = report().ml
    assert panels[0].keys[:2] == (
        "eval/held_out_nats/tla/flat",
        "eval/held_out_nats/tla/format",
    )
    # A rotation fits three targets in one run; their losses never share a chart.
    assert panels[1].keys[0] == "eval/held_out_nats/fra/format"


def test_dev_selection_is_stable_disjoint_and_does_not_read_held_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sequestered(population: Population) -> tuple[DeckExample, ...]:
        raise AssertionError("development attempted to open held-out decks")

    monkeypatch.setattr(Population, "held_out", sequestered)
    cards = format_cards(managym.format.Constructed([], min_cards=8))
    train = tuple(DeckExample(str(i), {"Forest": 8}) for i in range(1000))
    held_out = (DeckExample("secret", {"Mountain": 8}),)
    populations = {name: Population(cards, train, held_out) for name in ("fdn", "tla")}
    fit, dev = fold_splits(populations, "tla", smoke=False)
    assert len(dev["tla"]) == 900
    assert len(dev["fdn"]) == 100
    for name in populations:
        assert {row.pool_id for row in fit[name]}.isdisjoint(
            row.pool_id for row in dev[name]
        )
        assert len(fit[name]) + len(dev[name]) == len(train)
        assert not any(row.pool_id == "secret" for row in dev[name])
    reversed_tla = Population(cards, train[::-1], held_out)
    _, reversed_dev = fold_splits(
        {**populations, "tla": reversed_tla}, "tla", smoke=False
    )
    assert {row.pool_id for row in dev["tla"]} == {
        row.pool_id for row in reversed_dev["tla"]
    }


def test_true_profile_nmi_distinguishes_set_confounds_from_shared_codes() -> None:
    white = np.array([[1, 0, 0, 0, 0] + [0] * 8] * 8, dtype=np.float32)
    blue = np.array([[0, 1, 0, 0, 0] + [0] * 8] * 8, dtype=np.float32)
    assert profile_kmeans_nmi({"a": white, "b": blue}, 2) == 1.0
    mixed = np.concatenate([white, blue])
    assert profile_kmeans_nmi({"a": mixed, "b": mixed}, 2) == 0.0
