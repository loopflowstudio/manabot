"""The projection says what each stack entry targets."""

from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, cast

import managym
from managym.academy.server import GameSession
from managym.experience import (
    ExperienceFrame,
    InteractionOffer,
    LegacyHeroObservation,
)
from managym.experience_projection import decision_surface_view, stack_source


def targeted_bolt(want_permanent: bool) -> tuple[managym.Env, managym.Observation]:
    """Play random games of Bolts and Ogres until a Bolt on the stack has the wanted target."""
    setup = managym.GameSetup(
        [
            managym.PlayerConfig(
                name, {"Mountain": 12, "Lightning Bolt": 12, "Gray Ogre": 6}
            )
            for name in ("a", "b")
        ]
    )
    for seed in range(200):
        env = managym.Env(seed=seed, skip_trivial=True)
        observation, _ = env.reset(setup)
        rng = random.Random(seed)
        for _ in range(400):
            if env.is_game_over():
                break
            viewer = env.observation_for_player(0)
            targets = [
                target for entry in viewer.stack_objects for target in entry.targets
            ]
            if targets and all(
                (target.permanent_id is not None) == want_permanent
                for target in targets
            ):
                return env, viewer
            observation, *_ = env.step(
                rng.randrange(len(observation.action_space.actions))
            )
    raise AssertionError("no game reached a targeted Lightning Bolt")


def test_stack_entry_names_a_targeted_player() -> None:
    env, viewer = targeted_bolt(want_permanent=False)
    [entry] = decision_surface_view(env, 0)["stack_objects"]
    [target] = viewer.stack_objects[0].targets
    assert entry["targets"] == [{"kind": "player", "id": int(target.player_id)}]


def test_stack_entry_names_a_targeted_permanent_as_the_object_on_the_board() -> None:
    env, viewer = targeted_bolt(want_permanent=True)
    view = decision_surface_view(env, 0)
    [entry] = view["stack_objects"]
    [target] = entry["targets"]
    on_board = {
        permanent["id"]
        for side in ("agent", "opponent")
        for permanent in view[side]["battlefield"]
    }
    assert target["kind"] == "object"
    assert target["id"]["entity"] == int(
        viewer.stack_objects[0].targets[0].permanent_id
    )
    assert target["id"]["entity"] in on_board
    LegacyHeroObservation.model_validate(view)


def test_untargeted_entries_omit_targets() -> None:
    env, _ = targeted_bolt(want_permanent=False)
    view = decision_surface_view(env, 0)
    view["stack_objects"][0]["targets"] = []
    dumped = LegacyHeroObservation.model_validate(view).model_dump(mode="json")
    assert "targets" not in dumped["stack_objects"][0]


def test_spell_entry_names_its_card_on_the_stack() -> None:
    env, _ = targeted_bolt(want_permanent=False)
    view = decision_surface_view(env, 0)
    [entry] = view["stack_objects"]
    [card] = [card for side in ("agent", "opponent") for card in view[side]["stack"]]
    assert entry["object_id"] == card["id"]


def test_ability_entry_names_only_its_exact_public_source() -> None:
    entry = cast(managym.StackObject, SimpleNamespace(stack_object_id=85))
    exact = {"kind": "object", "id": {"entity": 16, "incarnation": 3}}
    assert stack_source(entry, {"stack_source:85": exact, "object:16": exact}) == 16
    # The card keeps its public id in the graveyard after leaving and
    # returning, but it is a new object (CR 400.7): no native source subject.
    assert stack_source(entry, {"object:16": exact}) is None


def choose(
    session: GameSession, frame: ExperienceFrame, offer: InteractionOffer
) -> ExperienceFrame:
    assert frame.prompt is not None
    outcome = session.hero_command(
        {
            "command_id": f"stack.{frame.revision}.{offer.id}",
            "match_id": frame.match_id,
            "expected_revision": frame.revision,
            "prompt_id": frame.prompt.id,
            "offer_id": offer.id,
            "answers": [],
        }
    )
    assert outcome["status"] == "accepted"
    return ExperienceFrame.model_validate(outcome["update"]["frame"])


def test_cast_trigger_names_its_spell_through_a_restored_snapshot(
    tmp_path: Path,
) -> None:
    """Cityscape Leveler's cast trigger names the spell under it as its source."""
    session = GameSession(trace_dir=tmp_path)
    config: dict[str, Any] = {
        "hero_deck": {"Mountain": 32, "Cityscape Leveler": 4, "Lightning Bolt": 4},
        "villain_deck": {"Plains": 40},
        "villain_type": "passive",
        "seed": 347,
        "auto_pass": False,
    }
    frame = ExperienceFrame.model_validate(
        session.new_game(config)["recovery"]["frame"]
    )
    if frame.action_space == "MODAL":
        keep = next(o for o in frame.offers if o.label == "Keep hand")
        frame = choose(session, frame, keep)
    env = session.env
    assert env is not None
    env.scenario_clear_hand(0)
    env.scenario_force_card_in_hand(0, "Cityscape Leveler")
    # A Bolt the hero can still cast stops at priority over the cast trigger.
    env.scenario_force_card_in_hand(0, "Lightning Bolt")
    for _ in range(9):
        env.scenario_force_battlefield(0, "Mountain", ready=True)
    session.obs = env.scenario_refresh()
    session.published_prompt = None
    frame = ExperienceFrame.model_validate(session._wire_message()["recovery"]["frame"])
    cast_offer = next(o for o in frame.offers if o.label == "Cast Cityscape Leveler")
    after = choose(session, frame, cast_offer)
    for _ in range(12):
        if len(after.projection.stack_objects or []) == 2:
            break
        after = choose(session, after, after.offers[0])
    entries = after.model_dump(mode="json", exclude_unset=True)["projection"][
        "stack_objects"
    ]
    [trigger, spell] = entries
    assert (trigger["kind"], spell["kind"]) == ("triggered_ability", "spell")
    assert trigger["source_object"] == spell["object_id"]
    assert "Destroy target nonland permanent" in trigger["label"]

    restored = env.snapshot().restore()
    assert decision_surface_view(restored, 0)["stack_objects"] == entries
