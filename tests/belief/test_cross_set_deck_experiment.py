from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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


def test_jobs_bound_each_target_and_optimizer_seed_separately() -> None:
    jobs = training_jobs(revision="main")
    cases = [
        *(("tla", seed, 2.5) for seed in SEEDS),
        *((target, seed, 1.5) for target in ("fdn", "vow", "fra") for seed in (0, 1)),
    ]
    assert [job.name for job in jobs] == [
        f"e0-{target}-s{seed}" for target, seed, _ in cases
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
        arm_names(target)
        == ("format", "color-bridge", "b1-slot", "b2-slot", "target-native")
        for target in ("fdn", "vow", "fra")
    )
    manifest = load_manifest()
    for job, (target, seed, hours) in zip(jobs, cases, strict=True):
        plain = job.plain()
        assert job.config.targets == (target,)
        assert job.config.seeds == (seed,)
        assert job.config.milestones == (1000, 2000, 3000)
        assert job.config.perms == 8
        assert job.seeds == (0,)
        assert job.max_usd == Decimal("0.75")
        assert job.max_hours == hours
        assert job.max_attempts == 3
        assert job.config.threads == job.config.workers == 1
        assert job.config.device == "cuda"
        assert job.smoke is not None
        assert job.smoke.smoke and job.smoke.device == "cpu"
        assert job.smoke.targets == (target,)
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
    assert panels[1].keys[:2] == (
        "eval/held_out_nats/fra/format",
        "eval/held_out_nats/fra/color-bridge",
    )


def test_partial_arm_replay_keeps_registered_checkpoint_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config(targets=("fdn",), smoke=True, device="cpu")
    monkeypatch.setenv("ETUDE_EXPERIMENT", "cross_set_deck_belief")
    monkeypatch.setenv("ETUDE_RUN", "e0-fdn-s0@0")
    monkeypatch.setenv("ETUDE_TRACK_DIR", str(tmp_path))
    monkeypatch.delenv("ETUDE_OUT", raising=False)
    saved: list[str] = []

    def train_steps(trainer, *, steps, scheduler, **kwargs):
        trainer.steps += steps
        trainer.optimizer.step()
        scheduler.step()
        return {}

    def save(model, path, **kwargs):
        saved.append(path.name)
        path.write_bytes(model)

    monkeypatch.setattr(e0, "train_steps", train_steps)
    monkeypatch.setattr(e0, "save_deck_hypothesizer", save)

    def fit(attempt: bytes, milestones: tuple[int, ...]) -> Path:
        trainer = SimpleNamespace(
            steps=0,
            model=attempt,
            optimizer=torch.optim.SGD([torch.zeros(())], lr=0.01),
            buffer=SimpleNamespace(num_games=1),
        )
        with e0.track(clocks=("fit_steps",), config=config, strict=True) as tracker:
            paths = {
                step: tracker.out / f"step-{step}.safetensors" for step in milestones
            }
            assert (
                e0.fit_checkpoints(
                    config,
                    trainer,
                    paths,
                    arm="format",
                    seed=0,
                    target="fdn",
                    tracker=tracker,
                    progress=0,
                )
                == trainer.steps
                == milestones[-1]
            )
            assert [record.at["fit_steps"] for record in tracker.checkpoints()] == list(
                milestones
            )
            return tracker.out

    out = fit(b"first attempt", (10,))
    monkeypatch.setenv("ETUDE_ATTEMPT", "2")
    assert fit(b"replayed weights differ", (10, 20)) == out
    assert saved == ["step-10.safetensors", "step-20.safetensors"]
    assert (out / "step-10.safetensors").read_bytes() == b"first attempt"
    assert (out / "step-20.safetensors").read_bytes() == b"replayed weights differ"


def test_rotation_reports_paired_slot_and_color_bridge_delta() -> None:
    cards = format_cards(managym.format.Constructed(["Lightning Strike"], min_cards=40))
    zero_reveal = e0.reveal_rows(
        (DeckExample("pool", {"Mountain": 39, "Lightning Strike": 1}),), cards
    )[0]

    def score(nonbasic_loss: float) -> e0.OrderedDeckScores:
        nonbasic = np.array([[nonbasic_loss]])
        zeros = np.zeros_like(nonbasic)
        draws = e0.DrawLossSplit(zeros, nonbasic)
        return e0.OrderedDeckScores(nonbasic, nonbasic, draws, zeros, draws)

    deltas = e0.contrasts(
        {0: zero_reveal},
        {
            arm: {0: score(loss)}
            for arm, loss in zip(
                ("format", "color-bridge", "b2-slot"), (5.0, 3.0, 1.0), strict=True
            )
        },
        cards,
    )
    paired = next(
        row
        for row in deltas
        if (row["arm"], row["baseline"], row["seed"]) == ("b2-slot", "color-bridge", 0)
    )
    assert paired["delta"] == -0.05
    assert paired["nonbasic_delta"] == -2.0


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
