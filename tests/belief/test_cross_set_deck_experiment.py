from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from experiments import cross_set_deck_belief as e0
from experiments.cross_set_deck_belief import (
    CORPUS_PATHS,
    SEEDS,
    Config,
    Population,
    arm_names,
    development_examples,
    fold_splits,
    profile_kmeans_nmi,
    report,
    training_jobs,
)
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_data import DeckExample
from manabot.data import load_manifest
import managym


def test_jobs_bound_each_optimizer_seed_separately() -> None:
    jobs = training_jobs(revision="main")
    assert [job.name for job in jobs] == [
        *(f"e0-tla-s{seed}" for seed in SEEDS),
        "e0-rotate-s0",
        "e0-rotate-s1",
    ]
    assert arm_names("tla") == (
        "format",
        "color",
        "color-bridge",
        "b1",
        "b1-slot",
        "b2",
        "b2-slot",
        "b2-slot-md50",
        "target-native",
    )
    assert all(
        arm_names(target) == ("format", "b1-slot", "b2-slot", "target-native")
        for target in ("fdn", "vow", "fra")
    )
    manifest = load_manifest()
    for job, seed in zip(jobs, (*SEEDS, 0, 1), strict=True):
        plain = job.plain()
        rotate = job.name.startswith("e0-rotate")
        assert job.config.targets == (("fdn", "vow", "fra") if rotate else ("tla",))
        assert job.config.seeds == (seed,)
        assert job.config.milestones == (1000, 2000, 3000)
        assert job.config.perms == 8
        assert job.seeds == (0,)
        assert job.max_usd == Decimal("0.75")
        assert job.max_hours == (2.0 if rotate else 1.8)
        assert job.max_attempts == 2
        assert job.config.threads == job.config.workers == 1
        assert job.config.device == "cuda"
        assert job.smoke is not None
        assert job.smoke.smoke and job.smoke.device == "cpu"
        assert job.smoke.milestones == (10, 20) and job.smoke.seeds == (seed,)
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
        "eval/held_out_nats/tla/format",
        "eval/held_out_nats/tla/color",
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
    train = tuple(DeckExample(str(i), {"Forest": 8}) for i in range(2500))
    held_out = (DeckExample("secret", {"Mountain": 8}),)
    populations = {name: Population(cards, train, held_out) for name in ("fdn", "tla")}
    fit, dev = fold_splits(populations, "tla", smoke=False)
    assert len(dev["tla"]) == 900
    assert len(dev["fdn"]) == 250
    for name in populations:
        assert {row.pool_id for row in fit[name]}.isdisjoint(
            row.pool_id for row in dev[name]
        )
        assert len(fit[name]) + len(dev[name]) == len(train)
        assert not any(row.pool_id == "secret" for row in dev[name])
    panels = development_examples(dev, "tla")
    assert {name: len(rows) for name, rows in panels.items()} == {
        "fdn": 200,
        "tla": 300,
    }
    assert panels == development_examples(
        {name: rows[::-1] for name, rows in dev.items()}, "tla"
    )
    assert len(fold_splits(populations, "fdn", smoke=False)[1]["fdn"]) == 250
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


def test_run_fold_uses_earlier_checkpoint_and_reuses_dev_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real CPU fits/checkpoints. Synthetic likelihoods distinguish the selected
    # step from the final fit, without requiring any assumption about quality.
    monkeypatch.setattr(e0, "arm_names", lambda target: ("format",))
    config = Config(targets=("tla",), smoke=True, device="cpu")
    populations = e0.smoke_populations()
    loaded: dict[int, str] = {}
    original_load = e0.load_deck_hypothesizer
    original_held_out = Population.held_out
    original_score_model = e0.score_model
    held_out_steps: list[str] = []
    original_fit = e0.prepare_fit
    fit_calls = 0

    def load(path, *args, **kwargs):
        model = original_load(path, *args, **kwargs)
        loaded[id(model)] = path.stem
        return model

    def dev_score(model, known, residual, capacities, *, member, perms, seed):
        step = loaded[id(model)]
        # Source dev prefers the final checkpoint, target dev the earlier one.
        early = step == "step-10"
        nll = residual.sum(axis=1) * (1 if early == (member == 3) else 2)
        return nll, nll

    def fit(*args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return original_fit(*args, **kwargs)

    def score(model, rows, *args, **kwargs):
        assert len(rows[0].pool_ids) == 16
        held_out_steps.append(loaded[id(model)])
        # Check scores can still be produced by the selected stored model.
        return original_score_model(model, rows, *args, **kwargs)

    def held_out(population):
        assert population is populations["tla"]
        assert len(list(tmp_path.glob("dev/step-*/*/format/seed-0.npz"))) == 8
        return original_held_out(population)

    monkeypatch.setattr(e0, "load_deck_hypothesizer", load)
    monkeypatch.setattr(e0.OpponentDeckHypothesizer, "order_bound_losses", dev_score)
    monkeypatch.setattr(e0, "prepare_fit", fit)
    monkeypatch.setattr(e0, "score_model", score)
    monkeypatch.setattr(Population, "held_out", held_out)
    assert e0.run_fold(config, "tla", populations, tmp_path, None, 0) == 20
    assert fit_calls == 1
    assert held_out_steps == ["step-10"]

    def forbidden(*args, **kwargs):
        pytest.fail("completed fit or dev checkpoint was recomputed")

    monkeypatch.setattr(e0, "prepare_fit", forbidden)
    monkeypatch.setattr(e0.OpponentDeckHypothesizer, "order_bound_losses", forbidden)
    assert e0.run_fold(config, "tla", populations, tmp_path, None, 0) == 20
    assert held_out_steps == ["step-10", "step-10"]
