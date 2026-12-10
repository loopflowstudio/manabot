"""The observe-only progress probe: paired deals, statistics and zero drift."""

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from etude.train.read import read
import numpy as np
import pytest
import torch

from manabot.backends.torch.collection import CollectionSession
from manabot.infra.profiler import Profiler
from manabot.infra.run_settings import RunSettings
from manabot.policy.checkpoint import read_safetensors
from manabot.recipes.builders import gray_ogre_self_play
from manabot.scene.config import SceneConfig
from manabot.training import progress_probe
from manabot.training.deck_schedule import DeckSchedule, DeckStage, stage_cohorts
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops import self_play as loop
from manabot.training.loops.self_play import SelfPlay
from manabot.training.progress_probe import (
    ProbeCohort,
    baseline_update,
    deal_statistics,
    play_probe_legs,
    probe_cohorts,
    probe_legs,
)
from managym import WORLD_SETUP, Deck
from tests.fixtures.self_play import latest, same_arrays, train

DECKS = UniformDecks(
    decks=(
        Deck({"Mountain": 8, "Gray Ogre": 8}),
        Deck({"Forest": 8, "Llanowar Elves": 8}),
    ),
    sampling="uniform-independent-v1",
    group_sizes=(1, 1),
    decklists="closed",
    entry_ids=("ogres", "elves"),
)
SCHEDULE = DeckSchedule(
    groups=("ogres", "elves"),
    stages=(
        DeckStage(name="elves", weights=(0, 1), updates=2, blend_updates=0),
        DeckStage(name="both", weights=(1, 1), updates=None, blend_updates=0),
    ),
)


@pytest.fixture(autouse=True)
def one_torch_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def self_play_settings(architecture: str, **run_settings: int) -> SelfPlay:
    base = gray_ogre_self_play(horizon=4)
    values = base.model_dump() | {
        "match": None,
        "deck_source": DECKS,
        "deck_schedule": SCHEDULE,
        "learning": DampedPolicyLearning(gradient="damped_policy", min_advantage=0),
        "transitions": 4,
        "batch_closure": "exact-quota",
        "run_settings": RunSettings(combat_probe_every=0, **run_settings),
    }
    if architecture == "scene":
        # Scene collection takes whole games only.
        values |= {
            "scene": SceneConfig(16, 2, depth=1),
            "model": None,
            "batch_closure": "complete-games",
        }
    else:
        values["model"] = base.model.model_copy(update={"world": WORLD_SETUP})
    return SelfPlay.model_validate(values)


def test_stages_inherit_every_group_an_earlier_stage_used() -> None:
    schedule = DeckSchedule(
        groups=("a", "b", "c"),
        stages=(
            DeckStage(name="a", weights=(1, 0, 0), updates=3, blend_updates=0),
            DeckStage(name="b", weights=(0, 1, 0), updates=2, blend_updates=0),
            DeckStage(name="all", weights=(1, 1, 1), updates=None, blend_updates=0),
        ),
    )
    partitions = [
        (c.stage, c.stage_start_update, c.old_groups, c.new_groups)
        for c in (stage_cohorts(schedule, update) for update in (3, 4, 6))
    ]
    assert partitions == [
        (0, 1, (), (0,)),
        (1, 4, (0,), (1,)),
        (2, 6, (0, 1), (2,)),
    ]
    assert [c.name for c in probe_cohorts(SCHEDULE, DECKS, 1)] == ["new"]
    assert probe_cohorts(SCHEDULE, DECKS, 3) == (
        ProbeCohort("old", ((1,),)),
        ProbeCohort("new", ((0,),)),
    )
    assert probe_cohorts(None, DECKS, 3) == (ProbeCohort("all", ((0, 1),)),)


def test_legs_follow_the_evaluation_pairing_order() -> None:
    pairing = pytest.importorskip("manabot.eval.pairing")
    matchup = pytest.importorskip("manabot.sim.matchup")
    spec = pairing.PairingSpec(
        matchup=matchup.DeckMatchup(
            population_sha256="0" * 64, entries=("a", "b"), lists=DECKS.decks
        ),
        deal=0,
        matchup_mode="cross",
        game_seconds=1,
        arena="probe",
    )
    expected = pairing.pairing_legs(SimpleNamespace(key="k"), spec)
    legs = probe_legs(DECKS, None, ProbeCohort("all", ((0, 1),)), stage=0, deals=16)
    mixed = next(legs[i : i + 4] for i in range(0, 64, 4) if _crosses(legs[i]))
    first, second = mixed[0].setup.hero_deck, mixed[0].setup.villain_deck
    decks = {"a": first, "b": second}
    for leg, planned in zip(mixed, expected, strict=True):
        assert leg.candidate_seat == planned.seat_players.index("candidate")
        assert (leg.setup.hero_deck, leg.setup.villain_deck) == tuple(
            decks[name] for name in planned.seat_decks
        )
    assert len({leg.seed for leg in mixed}) == 1
    assert mixed[0].seat_seeds == mixed[1].seat_seeds != mixed[2].seat_seeds
    assert legs == probe_legs(
        DECKS, None, ProbeCohort("all", ((0, 1),)), stage=0, deals=16
    )


def _crosses(leg: progress_probe.ProbeLeg) -> bool:
    return leg.setup.hero_deck != leg.setup.villain_deck


def test_a_deal_counts_only_when_all_four_legs_do() -> None:
    assert deal_statistics([1, 1, 1, 1, 0, 0, 0, 0, 1, None, 1, 1]) == {
        "deals": 2,
        "games": 11,
        "invalid_games": 1,
        "win_rate": 0.5,
        "se": 0.5,
    }
    assert deal_statistics([None] * 4) == {"deals": 0, "games": 0, "invalid_games": 4}
    assert "se" not in deal_statistics([1, 1, 1, 1])


def test_the_baseline_is_the_stage_first_saved_policy(tmp_path: Path) -> None:
    (tmp_path / "policies").mkdir()
    assert baseline_update(tmp_path, "ema", 11, 14) is None
    for update, weights in ((9, "ema"), (12, "ema"), (13, "ema"), (10, "raw")):
        (tmp_path / f"policies/{update:08d}-{weights}.safetensors").touch()
    assert baseline_update(tmp_path, "ema", 11, 14) == 12
    assert baseline_update(tmp_path, "raw", 11, 14) == 10


@pytest.mark.parametrize("architecture", ["v11", "scene"])
def test_a_policy_splits_its_own_deals_at_any_slot_count(
    architecture: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = self_play_settings(architecture)
    learner, _ = loop.create(settings, seed=3)
    agent = learner.agent
    legs = probe_legs(DECKS, None, ProbeCohort("all", ((0, 1),)), stage=0, deals=3)
    numerics = CollectionSession(
        device="cpu", seed=0, layout=loop.collection_layout(settings)
    )
    with ExitStack() as scopes:
        scope = scopes.enter_context(numerics.scope(agent))

        def forward(rows):
            return scope.sample(rows, Profiler()).log_probabilities

        def play(opponent, slots: int):
            return play_probe_legs(
                agent.observation_space, legs, forward, opponent, slots=slots
            )

        mirrored = play(forward, 12)
        assert mirrored == play(forward, 5)
        result = deal_statistics(mirrored)
        assert (result["win_rate"], result["se"], result["invalid_games"]) == (
            0.5,
            0,
            0,
        )
        heuristic = play(None, 5)
        assert heuristic == play(None, 1)
        assert None not in heuristic
        monkeypatch.setattr(progress_probe, "PROBE_MAX_STEPS", 1)
        assert play(forward, 5) == [None] * len(legs)


def _tensors(root: Path) -> dict[str, np.ndarray]:
    return {
        f"{path.name}/{name}": array
        for path in latest(root).path.glob("*.safetensors")
        for name, array in read_safetensors(path)[0].items()
    }


@pytest.mark.parametrize("architecture", ["v11", "scene"])
def test_probing_a_run_leaves_its_training_unchanged(
    tmp_path: Path, architecture: str
) -> None:
    for every in (0, 1):
        train(
            tmp_path / str(every),
            self_play_settings(
                architecture, progress_probe_every=every, progress_probe_deals=2
            ),
            updates=4,
        )
    plain, probed = tmp_path / "0", tmp_path / "1"
    same_arrays(_tensors(plain), _tensors(probed))

    recorded = read(probed / "track", "test", "portable")
    assert list(recorded.points("progress_probe/stage", "updates").y) == [0, 0, 1, 1]
    assert list(recorded.points("progress_probe/stage_start_update", "updates").y) == [
        1,
        1,
        3,
        3,
    ]
    # The first probed update compares the weights after it with the initial ones.
    for cohort, probes in (("new", 4), ("old", 2)):
        for opponent in ("stage_start", "native_v4"):
            points = recorded.points(
                f"progress_probe/{cohort}/{opponent}/games", "updates"
            )
            assert list(points.y) == [8] * probes
    tables = recorded.read_table("progress_probe", "updates")
    assert [len(table.rows) for table in tables] == [2, 2, 4, 4]
    # The stage baseline is a policy file that Etude never registers.
    assert (probed / "out/policies/00000002-ema.safetensors").exists()
    assert {cp.at["updates"] for cp in recorded.checkpoints} == {0, 4}
