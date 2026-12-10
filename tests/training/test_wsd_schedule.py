"""The Warmup-Stable-Decay learning rate on the damped policy rule."""

from pathlib import Path

from etude.train.read import read
from pydantic import ValidationError
import pytest

from manabot.training.learning import DampedPolicyLearning, WsdSchedule
from manabot.training.loops.self_play import resume_learning
from tests.fixtures.scheduled_self_play import self_play_settings
from tests.fixtures.self_play import train


def damped(**changes: object) -> DampedPolicyLearning:
    return DampedPolicyLearning(gradient="damped_policy", **changes)


def wsd(**changes: object) -> WsdSchedule:
    values = {"peak_lr": 1e-3, "final_lr": 1e-4} | changes
    return WsdSchedule.model_validate(values)


def test_warmup_plateau_and_decay() -> None:
    cosine = wsd(decay_start_update=7, decay_updates=4)
    learning = damped(warmup_updates=2, wsd_schedule=cosine)
    rates = [learning.rates(update)[0] for update in range(1, 13)]
    assert rates == pytest.approx(
        [0, 5e-4, 1e-3, 1e-3, 1e-3, 1e-3]
        + [8.68198e-4, 5.5e-4, 2.31802e-4, 1e-4, 1e-4, 1e-4]
    )
    linear = wsd(decay_start_update=7, decay_updates=4, decay_kind="linear")
    assert [linear.at(update) for update in (6, 7, 8, 10, 11)] == pytest.approx(
        [1e-3, 7.75e-4, 5.5e-4, 1e-4, 1e-4]
    )
    assert wsd().at(1_000_000) == 1e-3
    # Only the learning rate changes.
    for update in (1, 8, 40):
        assert learning.rates(update)[1] == damped().rates(update)[1]


@pytest.mark.parametrize(
    "build",
    [
        lambda: wsd(final_lr=2e-3),
        lambda: wsd(decay_start_update=5),
        lambda: wsd(decay_updates=5),
        lambda: damped(
            warmup_updates=5,
            wsd_schedule=wsd(decay_start_update=5, decay_updates=2),
        ),
    ],
)
def test_inconsistent_schedules_are_refused(build) -> None:
    with pytest.raises(ValidationError):
        build()


def test_resume_keeps_the_schedule_it_started_with() -> None:
    older = damped().model_dump(mode="json")
    del older["wsd_schedule"]
    resume_learning(older, damped().model_dump(mode="json"))
    saved, moved = (
        damped(wsd_schedule=wsd(decay_start_update=start, decay_updates=2)).model_dump(
            mode="json"
        )
        for start in (5, 6)
    )
    resume_learning(saved, saved)
    with pytest.raises(ValueError, match="differ"):
        resume_learning(saved, moved)


def test_a_self_play_run_logs_the_schedule(tmp_path: Path) -> None:
    schedule = wsd(decay_start_update=3, decay_updates=2, decay_kind="linear")
    settings = self_play_settings("v11")
    learning = settings.learning.model_copy(
        update={"warmup_updates": 1, "wsd_schedule": schedule}
    )
    train(tmp_path, settings.model_copy(update={"learning": learning}), updates=4)
    recorded = read(tmp_path / "track", "test", "portable")
    assert list(recorded.points("learning_rate", "updates").y) == pytest.approx(
        [0, 1e-3, 5.5e-4, 1e-4]
    )
