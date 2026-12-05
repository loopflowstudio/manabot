"""Continuous deck schedules through native deals and portable Etude saves."""

from collections.abc import Iterator
import json
from pathlib import Path

from etude.train.read import read
from etude.train.state import RestoredState
from pydantic import ValidationError
import pytest
import torch

from manabot.env.observation import ObservationSpace
from manabot.policy.checkpoint import read_safetensors
from manabot.recipes.builders import gray_ogre_self_play
from manabot.training.deck_schedule import (
    DeckSchedule,
    DeckStage,
    active_group_weights,
    active_stage,
)
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.loops.self_play import Counts, SelfPlay
from manabot.training.rollout.collection import StreamRootState
from manabot.training.state.continuation import HostContinuation, read_host
from manabot.training.state.training_setup import (
    AdmittedSetup,
    collection_settings,
    resume_setup,
)
from managym import WORLD_SETUP, Deck
from tests.fixtures.self_play import latest, same_arrays, stop_after, train


@pytest.fixture(autouse=True)
def one_torch_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def schedule() -> DeckSchedule:
    return DeckSchedule(
        groups=("ogres", "elves"),
        stages=(
            DeckStage(name="elves", weights=(0, 4), updates=2, blend_updates=0),
            DeckStage(name="ogres", weights=(9, 0), updates=None),
        ),
    )


@pytest.fixture
def settings(schedule: DeckSchedule) -> SelfPlay:
    base = gray_ogre_self_play(horizon=4)
    return SelfPlay.model_validate(
        base.model_dump()
        | {
            "match": None,
            "deck_source": UniformDecks(
                decks=(
                    Deck({"Mountain": 8, "Gray Ogre": 8}),
                    Deck({"Forest": 8, "Llanowar Elves": 8}),
                ),
                sampling="uniform-independent-v1",
                group_sizes=(1, 1),
                decklists="closed",
                entry_ids=("ogres", "elves"),
            ),
            "deck_schedule": schedule,
            "model": base.model.model_copy(update={"world": WORLD_SETUP}),
            "learning": DampedPolicyLearning(
                gradient="damped_policy",
                iteration_schedule=IterationSchedule(steps=4, reference_steps=20),
                filter_scope="actor",
            ),
            "transitions": 2,
            "batch_closure": "exact-quota",
        }
    )


def test_blends_normalized_targets_on_the_one_based_update_clock(
    schedule: DeckSchedule,
) -> None:
    assert DeckSchedule.model_validate_json(schedule.model_dump_json()) == schedule
    assert [active_stage(schedule, update) for update in (1, 2, 3, 20)] == [0, 0, 1, 1]
    for update, expected in {
        1: (0, 1),
        2: (0, 1),
        3: (0.1, 0.9),
        7: (0.5, 0.5),
        11: (0.9, 0.1),
        12: (1, 0),
        100: (1, 0),
    }.items():
        assert active_group_weights(schedule, update) == pytest.approx(expected)
    with pytest.raises(ValueError, match="update must be positive"):
        active_group_weights(schedule, 0)


@pytest.mark.parametrize(
    "change",
    [
        {"weights": ()},
        {"weights": (0, 0)},
        {"weights": (1, -1)},
        {"weights": (1, float("nan"))},
        {"weights": (1, float("inf"))},
        {"weights": (1e308, 1e308)},
        {"updates": 0},
        {"blend_updates": -1},
        {"blend_updates": 3},
    ],
)
def test_rejects_invalid_stage(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DeckStage.model_validate(
            dict(name="a", weights=(1, 0), updates=2, blend_updates=2) | change
        )


@pytest.mark.parametrize(
    "change",
    [
        {"groups": ()},
        {"groups": ("a", " ")},
        {"groups": ("a", "a")},
        {"groups": ("a",)},
        {"same_group_prob": 1.1},
        {"same_group_prob": -0.1},
        {"same_group_prob": float("nan")},
        {"stages": ()},
    ],
)
def test_rejects_invalid_schedule(
    schedule: DeckSchedule, change: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        DeckSchedule.model_validate(schedule.model_dump() | change)


def test_only_the_last_stage_is_open_ended(schedule: DeckSchedule) -> None:
    with pytest.raises(ValidationError, match="only the last deck stage"):
        DeckSchedule(groups=schedule.groups, stages=schedule.stages[::-1])


def test_schedule_needs_a_matching_grouped_source(settings: SelfPlay) -> None:
    source = settings.deck_source
    assert source is not None
    for change in (
        {"match": source.match_config(), "deck_source": None},
        {"deck_source": source.model_dump() | {"group_sizes": (2,)}},
        {
            "deck_source": source.model_dump()
            | {"sampling": "uniform-distinct-v1", "group_sizes": ()}
        },
    ):
        with pytest.raises(ValidationError, match="deck_schedule requires"):
            SelfPlay.model_validate(settings.model_dump() | change)


def _roots(saved: RestoredState) -> list[StreamRootState]:
    return HostContinuation.model_validate_json(read_host(saved.path)).collector.streams


def test_settled_slots_deal_next_stage_before_saving(
    tmp_path: Path, settings: SelfPlay, schedule: DeckSchedule
) -> None:
    abrupt = DeckSchedule(
        groups=schedule.groups,
        stages=(
            DeckStage(name="elves", weights=(0, 1), updates=1, blend_updates=0),
            DeckStage(name="ogres", weights=(1, 0), updates=None, blend_updates=0),
        ),
    )
    complete = settings.model_copy(
        update={"batch_closure": "complete-games", "deck_schedule": abrupt}
    )
    train(tmp_path, complete, updates=1)
    saved = latest(tmp_path)
    counts = Counts.model_validate(saved.record.extra)
    assert counts.games == settings.streams
    assert counts.updates == 1
    for root in _roots(saved):
        assert not root.recipe.actions
        assert (
            root.recipe.match.hero_deck
            == root.recipe.match.villain_deck
            == {
                "Mountain": 8,
                "Gray Ogre": 8,
            }
        )


def test_resume_replays_old_deals_at_the_start_of_a_ten_update_blend(
    tmp_path: Path, settings: SelfPlay, schedule: DeckSchedule
) -> None:
    whole, split = tmp_path / "whole", tmp_path / "split"
    train(whole, settings, updates=4)
    stop_after(split, settings, 2)
    # The first blend draw at seed 10020 selects ogres, but this retained
    # prefix came from the old elves-only stage and must keep its setup.
    for slot, root in enumerate(_roots(latest(split))):
        assert root.recipe.seed == 10019 + slot
        assert root.recipe.actions
        assert (
            root.recipe.match.hero_deck
            == root.recipe.match.villain_deck
            == {
                "Forest": 8,
                "Llanowar Elves": 8,
            }
        )
    train(split, settings, updates=4, resume=True)
    expected, actual = latest(whole), latest(split)
    for file in ("continuation.json", "sampling.safetensors"):
        assert (actual.path / file).read_bytes() == (expected.path / file).read_bytes()
    same_arrays(
        read_safetensors(actual.path / "learner.safetensors")[0],
        read_safetensors(expected.path / "learner.safetensors")[0],
    )
    counts = Counts.model_validate(actual.record.extra)
    assert counts.updates == 4 and counts.optimizer_updates > 0
    assert counts.model_dump(exclude={"training_seconds"}) == Counts.model_validate(
        expected.record.extra
    ).model_dump(exclude={"training_seconds"})

    assert isinstance(settings.learning, DampedPolicyLearning)
    for root in (whole, split):
        data = read(root / "track", "test", "portable")
        for name, values in (
            ("deck_schedule/stage", [0, 0, 1, 1]),
            ("deck_schedule/weight/ogres", [0, 0, 0.1, 0.2]),
            ("deck_schedule/weight/elves", [1, 1, 0.9, 0.8]),
            ("tau", [settings.learning.rates(u)[1] for u in range(1, 5)]),
        ):
            points = data.points(name, "updates")
            assert list(points.x) == [1, 2, 3, 4]
            assert list(points.y) == pytest.approx(values)

    records = split / "out/runs/test/portable/_training/attempts"
    for start in (0, 2):
        attempt = json.loads((records / f"{start}.json").read_bytes())
        assert "deck_source" not in attempt["settings"]
        assert attempt["settings"]["deck_schedule"] == schedule.model_dump(mode="json")
        assert (
            attempt["inputs"]["collection"]["deck_schedule"]
            == attempt["settings"]["deck_schedule"]
        )


def test_mixed_blend_boundary_counts_only_played_roots_and_actual_choosers(
    tmp_path: Path, settings: SelfPlay
) -> None:
    schedule = DeckSchedule(
        groups=("elves", "ogres"),
        stages=(
            DeckStage(name="elves", weights=(1, 0), updates=1, blend_updates=0),
            DeckStage(name="ogres", weights=(0, 1), updates=None, blend_updates=2),
        ),
        same_group_prob=0,
    )
    elves = Deck({"Forest": 4, "Llanowar Elves": 4})
    ogres = Deck({"Mountain": 4, "Gray Ogre": 4})
    source = UniformDecks(
        decks=(elves, ogres),
        sampling="uniform-independent-v1",
        group_sizes=(1, 1),
        decklists="closed",
    )
    mixed = settings.model_copy(
        update={"deck_schedule": schedule, "deck_source": source, "transitions": 13}
    )
    whole, split = tmp_path / "whole", tmp_path / "split"
    train(whole, mixed, updates=2)
    stop_after(split, mixed, 1)
    old, new = [r.recipe for r in _roots(latest(split))]
    assert (old.seed, len(old.actions)) == (10019, 13)
    assert old.match.hero_deck == old.match.villain_deck == elves.main
    assert (new.seed, len(new.actions)) == (10022, 0)
    assert new.match.hero_deck == new.match.villain_deck == ogres.main
    train(split, mixed, updates=2, resume=True)
    assert (latest(whole).path / "continuation.json").read_bytes() == (
        latest(split).path / "continuation.json"
    ).read_bytes()

    # The old elves match still contributes decisions at u2 but no start.
    # The predealt ogre mirror counts at u2, plus two ogre-vs-elf fresh games.
    for folder in (whole, split):
        data = read(folder / "track", "test", "portable")
        for name, values in {
            "weight/elves": (1, 0.5),
            "started/elves": (4, 2),
            "started/ogres": (0, 4),
            "pairs/elves/elves": (2, 0),
            "pairs/elves/ogres": (0, 0),
            "pairs/ogres/elves": (0, 2),
            "pairs/ogres/ogres": (0, 1),
            "decisions/elves": (26, 6),
            "decisions/ogres": (0, 20),
        }.items():
            points = data.points(f"deck_schedule/{name}", "updates")
            assert tuple(points.x) == (1, 2)
            assert tuple(points.y) == values, name


def test_identical_deck_entries_keep_their_scheduled_group(
    tmp_path: Path, settings: SelfPlay
) -> None:
    deck = Deck({"Forest": 8, "Llanowar Elves": 8})
    source = UniformDecks(
        decks=(deck, deck),
        sampling="uniform-independent-v1",
        group_sizes=(1, 1),
        decklists="closed",
    )
    schedule = DeckSchedule(
        groups=("first/group", "second"),
        stages=(DeckStage(name="first", weights=(1, 0), updates=None),),
    )
    train(
        tmp_path,
        settings.model_copy(update={"deck_source": source, "deck_schedule": schedule}),
        updates=1,
    )
    data = read(tmp_path / "track", "test", "portable")
    assert list(data.points("deck_schedule/started/first%2Fgroup", "updates").y) == [4]
    assert list(data.points("deck_schedule/started/second", "updates").y) == [0]


def test_resume_refuses_added_removed_or_changed_schedule(
    tmp_path: Path, settings: SelfPlay, schedule: DeckSchedule
) -> None:
    scheduled, plain = tmp_path / "scheduled", tmp_path / "plain"
    unscheduled = settings.model_copy(update={"deck_schedule": None})
    train(scheduled, settings, updates=1)
    train(plain, unscheduled, updates=1)
    changed = schedule.model_copy(update={"same_group_prob": 0.0})
    for root, retry in (
        (scheduled, unscheduled),
        (scheduled, settings.model_copy(update={"deck_schedule": changed})),
        (plain, settings),
    ):
        with pytest.raises(
            ValueError, match="collection setting deck_schedule differs"
        ):
            train(root, retry, updates=2, resume=True)
        assert latest(root).record.at["updates"] == 1


def test_unbound_legacy_save_cannot_opt_into_a_schedule(settings: SelfPlay) -> None:
    assert settings.deck_source is not None
    setup = AdmittedSetup(
        decks=settings.deck_source.match_config(),
        behavior=settings.behavior,
        collection=collection_settings(settings),
        policy_input={"readings": {}, "buffers": {}},
        pretrained=None,
        teacher=None,
    )
    with pytest.raises(ValueError, match="collection setting deck_schedule differs"):
        resume_setup(None, setup, ObservationSpace(settings.observation))
