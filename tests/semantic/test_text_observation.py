"""Native representation proofs: visibility, complete choices and safe execution."""

import ast
from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from typing import Any, Literal

import numpy as np
import pytest

from manabot.env.match import Match
from manabot.env.observation import (
    CARD_PERMISSION_INDEX,
    FACT_ABILITY_RESOLUTION,
    FACT_ID_INDEX,
    FACT_KIND_INDEX,
    FACT_VALUE_INDEX,
    PERMANENT_ONCE_EACH_TURN_INDEX,
    ObservationSpace,
    column,
)
from manabot.infra.config import ObservationConfig
from manabot.policy.spans import batch_layout
from manabot.semantic.learning import TOKEN_KINDS
from manabot.semantic.text_observation import (
    _OBLIGATIONS,
    _STAGES,
    RepresentationOverflow,
    TextDecision,
    TextEncodingError,
    capture_text_decision,
    effect_phrase,
    render_decision,
    resolve_action,
    submit_response,
)
from manabot.sim.frames import (
    VIEWER_FRAME_VERSION,
    command_for_offer,
    recorded_viewer_frame,
)
from manabot.verify.text_observation import (
    keep_opening_hands,
    priority_root,
    reset_to_first_main,
    run_demo,
    target_payment_branches,
)
import managym
from managym._managym import _scene
from managym.academy.attempts import AttemptStore
from managym.academy.server import GameSession
from managym.academy.trace import GameConfig
from managym.bots import passive_policy
from managym.decision import SemanticContractError
from managym.decision_capture import KEYWORD_COLUMNS, KEYWORD_NAMES, DecisionInput
from managym.decision_memory import DecisionRecord, read_records
from managym.experience_projection import (
    decision_surface_view,
    describe_actions,
    serialize_observation,
)
from tests.fixtures.observation_rows import observation_arrays
from tests.fixtures.representation import advance_to_next_turn, sylvan_library_draw_root


def test_every_native_decision_code_has_a_label() -> None:
    assert len(_OBLIGATIONS) == managym.MAX_DECISION_CODE + 1


@pytest.mark.parametrize(
    ("modification", "phrase"),
    [
        ("CantGainLife", "can't gain life"),
        ("DamageCantBePrevented", "damage can't be prevented"),
        ("AdditionalLandPlay", "may play an additional land each turn"),
        ("Suspected", "suspected (menace, can't block)"),
        ("NothingCanBeCountered", "spells and abilities can't be countered"),
        (
            "EachCreatureAttacksAndAvoidsController",
            "each creature attacks a player other than the effect's controller if able",
        ),
        ("CastOnlyFromHand", "can cast spells only from their hand"),
        (
            "CantCastOrActivateNonmana",
            "can't cast spells or activate nonmana abilities",
        ),
        ("CantCastOrActivate", "can't cast spells or activate abilities"),
        ("HandRevealed", "plays with their hand revealed"),
        (
            "CantLoseAndOpponentsCantWin",
            "can't lose the game and their opponents can't win the game",
        ),
        ("CantAttackYou", "can't attack the effect's controller"),
        (
            "CantBlockYourCreatures",
            "can't block creatures the effect's controller controls",
        ),
    ],
)
def test_player_rule_effect_text_without_native_description(
    modification: str, phrase: str
) -> None:
    effect = managym.ContinuousEffect()
    effect.modification = modification
    assert effect_phrase(effect) == phrase


# Modifications whose records always arrive with a native description.
NATIVELY_DESCRIBED = frozenset(
    """AddChosenColor AddChosenCreatureType AddColors AddTypes CantCast CantCastMoreThan
    CantPhaseIn Copy EntersWithCounters ExileOnResolve GrantActivated GrantEmbalm
    GrantStatic GrantTriggered GraveyardInstead LoyaltyAtInstantSpeed MaxHandSize
    ModifyCounters ModifyDamage MultiplyTokens Regenerate RemoveTypes SetChosenColor SetColors SetName
    SetTypes StateBasedActionDoesntApply TriggersAdditionalTime""".split()
)


def test_every_modification_without_description_is_phrased() -> None:
    """A new engine modification fails here until it is phrased or described."""
    names = {
        name.removeprefix("Modification::")
        for _, name, *_ in managym.record_vocabulary()
        if name.startswith("Modification::")
    }
    assert NATIVELY_DESCRIBED <= names
    unphrased = set()
    for name in names:
        effect = managym.ContinuousEffect()
        effect.modification = name
        effect.power = effect.toughness = effect.amount = 0
        try:
            effect_phrase(effect)
        except TextEncodingError:
            unphrased.add(name)
    assert unphrased == NATIVELY_DESCRIBED


def test_damage_cant_be_prevented_reaches_text_in_the_extra_turn() -> None:
    env = priority_root(("Alchemist's Gambit",), ("Mountain",) * 3)
    # The card's own rules text says "can't be prevented", so wait for the effect.
    decision = _play_until(env, ("(Alchemist's Gambit)",), "SHARED CONTINUOUS EFFECTS")
    assert re.search(
        r"^Effect 1: until end of turn: damage can't be prevented",
        render_decision(decision.capture_json).text,
        re.MULTILINE,
    )


def _advance_quietly(
    env: managym.Env, until: Callable[[TextDecision], bool]
) -> TextDecision:
    """Pay, pass and decline until `until` holds for the offered decision."""
    for _ in range(80):
        decision = capture_text_decision(env)
        if until(decision):
            return decision
        index = next(
            (
                i
                for i, action in enumerate(decision.actions)
                if action.description.startswith(("Pay", "Pass", "Do not", "Decline"))
            ),
            0,
        )
        submit_response(env, decision, decision.actions[index].reference)
    raise AssertionError("the awaited decision was never offered")


def test_summon_fenrir_counter_effect_names_the_creature_spell() -> None:
    env = priority_root(
        ("Summon: Fenrir", "Gray Ogre"), ("Forest",) * 5 + ("Mountain",) * 3
    )
    _choose(env, "(Summon: Fenrir)")

    def chapter_two_waiting(decision: TextDecision) -> bool:
        return (
            "lore counters 2" in decision.text
            and not env.observation_for_player(0).stack_objects
            and any("(Gray Ogre)" in a.description for a in decision.actions)
        )

    _advance_quietly(env, chapter_two_waiting)
    _choose(env, "(Gray Ogre)")
    decision = _advance_quietly(env, lambda d: "Effect 1:" in d.text)
    assert render_decision(decision.capture_json).text == decision.text
    [line] = [x for x in decision.text.splitlines() if x.startswith("Effect 1:")]
    assert "plus_one_plus_one counters: 1" in line
    assert "affects S1 (Gray Ogre)" in line

    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    link = payload["objects"][str(state["stack_objects"][0]["card"]["id"])]
    link["incarnation"] += 1
    with pytest.raises(TextEncodingError, match="stale shared-effect incarnation"):
        render_decision(_redigest(payload))
    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    state["shared_effects"][0]["members"][0]["target"]["object_id"] = 999_999
    with pytest.raises(TextEncodingError, match="unresolved shared-effect object"):
        render_decision(_redigest(payload))


def test_every_native_continuation_stage_is_admitted() -> None:
    """A stage the engine publishes but the text agent rejects makes that
    decision unplayable for a model (Theorist's Sanctum's behold did)."""
    source = (
        Path(__file__).parents[2] / "managym" / "src" / "decision_context.rs"
    ).read_text()
    native = set(re.findall(r'\(\s*"([a-z_]+)",\s*(?:"|cast_option)', source))
    native |= set(re.findall(r'view\.stage = "([a-z_]+)"', source))
    assert {"behold", "miracle", "proliferate", "attach_on_entry"} <= native
    assert native <= _STAGES, sorted(native - _STAGES)


def test_printed_minimum_blockers_reaches_text_and_academy() -> None:
    env = priority_root((), ("Relentless X-ATM092",))
    decision = capture_text_decision(env)
    assert (
        "Rules: This creature can't be blocked except by three or more creatures."
        in decision.text
    )
    actor = env.current_agent_index()
    [robot] = decision_surface_view(env, actor)["agent"]["battlefield"]
    assert robot["restrictions"] == [{"kind": "min_blockers", "amount": 3}]


def test_beam_me_up_spell_is_not_called_flashback() -> None:
    """Beam me up shares flashback's exile on leaving the stack, not its name."""
    env = priority_root(("Raging Goblin", "Open Communications"), ("Island",) * 6)
    env.scenario_force_battlefield(env.current_agent_index(), "Raging Goblin")
    env.scenario_refresh()
    for label in ("(Open Communications)", "Pass priority", "Pass priority"):
        _choose(env, label)
    _choose(env, "beam me up")
    _choose(env, "Return Raging Goblin")
    while not env.observation_for_player(0).stack_objects:
        _choose(env, "Island")
    text = capture_text_decision(env).text
    assert "cast with beam me up; exiled as it leaves the stack" in text
    assert "cast with flashback" not in text
    [spell] = decision_surface_view(env, env.current_agent_index())["stack_objects"]
    assert spell["cast_with"] == "BeamMeUp" and not spell.get("flashback")


def test_power_up_activations_reach_text_and_academy_before_limit_is_spent() -> None:
    quicksilver = "Quicksilver, Brash Blur"
    env = priority_root(
        (), (quicksilver, "Wonder Man, Hollywood Hero") + ("Mountain",) * 10
    )
    actor = env.current_agent_index()
    for count in range(3):
        decision = capture_text_decision(env)
        [line] = [
            line
            for line in decision.text.splitlines()
            if line.startswith("P") and f"({quicksilver}) [" in line
        ]
        if count:
            assert f"power-up abilities activated {count};" in line
        else:
            assert "power-up abilities activated" not in line
        assert ("used-up abilities" in line) == (count == 2)
        [permanent] = [
            p
            for p in decision_surface_view(env, actor)["agent"]["battlefield"]
            if p["name"] == quicksilver
        ]
        assert permanent.get("power_up_activations") == (count or None)
        if count < 2:
            _choose(env, f"({quicksilver}); ability 1")
            _choose(env, "Pass priority")
            _choose(env, "Pass priority")


def test_prepared_designation_reaches_text() -> None:
    """The prepared record carries no description, so the text agent
    renders it by name; an unknown name would fail every later decision."""
    deck = {"Plains": 6, "Island": 5, "Swamp": 4, "Mountain": 5, "Forest": 4}
    deck["Goblin Glasswright"] = 16
    players = [managym.PlayerConfig(name, deck) for name in ("a", "b")]
    env = managym.Env(seed=100)
    obs, _ = env.reset(managym.GameSetup(players, mana_payment=("auto", "auto")))
    rng = random.Random(100)
    for _ in range(400):
        viewer = env.observation_for_player(env.current_agent_index())
        if any(
            "prepared" in permanent.designations
            for permanent in viewer.agent_permanents
        ):
            break
        actions = obs.action_space.actions
        casts = [
            i
            for i, action in enumerate(actions)
            if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
        ]
        obs, *_ = env.step(rng.choice(casts) if casts else rng.randrange(len(actions)))
    else:
        pytest.fail("no permanent became prepared")
    text = capture_text_decision(env).text
    assert re.search(r"Goblin Glasswright[^\n]*; prepared", text)


def test_suspected_creature_reaches_text_without_rust_debug() -> None:
    """Suspected is a designation; its menace and can't-block static
    read as rules text, never as `StaticRestriction { .. }`."""
    deck = {"Mountain": 24, "J. Jonah Jameson": 16}
    players = [managym.PlayerConfig(name, deck) for name in ("a", "b")]
    env = managym.Env(seed=100)
    obs, _ = env.reset(managym.GameSetup(players, mana_payment=("auto", "auto")))
    rng = random.Random(100)
    for _ in range(600):
        viewer = env.observation_for_player(env.current_agent_index())
        if any(
            "suspected" in permanent.designations
            for permanent in (*viewer.agent_permanents, *viewer.opponent_permanents)
        ):
            break
        actions = obs.action_space.actions
        casts = [
            i
            for i, action in enumerate(actions)
            if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
        ]
        obs, *_ = env.step(rng.choice(casts) if casts else rng.randrange(len(actions)))
    else:
        pytest.fail("no permanent became suspected")
    text = capture_text_decision(env).text
    assert "; suspected" in text
    assert "can't block" in text
    assert "StaticRestriction" not in text


# Rust `Debug` names that once reached model text.
_RUST_DEBUG = re.compile(
    r"StaticAbility|ObjectClause|ZoneSet|CardPredicate|CastChoices|CostComponent"
    r"|PlayTerms|EffectiveTrigger|GrantKey|AbilityGrant|\w::\w|Some\("
)


def test_an_authored_static_grant_reads_as_card_text() -> None:
    env = priority_root(("Rancor",), ("Steelclad Spirit", "Forest", "Gray Ogre"))
    _choose(env, "(Rancor)")
    _choose(env, "(Gray Ogre)")
    text = _advance_quietly(env, lambda d: "Effect 1:" in d.text).text
    assert "gains ‘This can attack as though it didn't have defender’" in text
    assert not _RUST_DEBUG.search(text)


def test_a_resolution_choice_states_what_may_be_chosen() -> None:
    env = priority_root(("Cycle of Renewal",), ("Forest",) * 3)
    _choose(env, "(Cycle of Renewal)")
    text = _advance_quietly(env, lambda d: "choice:" in d.text).text
    assert "choice: Choose a land you control;" in text
    assert not _RUST_DEBUG.search(text)


def test_a_departed_creature_keeps_its_granted_triggers_as_text() -> None:
    env = priority_root(
        ("Astrologian's Planisphere", "Fling"),
        ("Island",) * 5 + ("Mountain",) * 3,
    )
    _choose(env, "(Astrologian's Planisphere)")
    _advance_quietly(
        env,
        lambda d: (
            not env.observation_for_player(0).stack_objects
            and any(a.description.endswith("(Fling)") for a in d.actions)
            and "(Hero Token)" in d.text
        ),
    )
    _choose(env, "(Fling)")
    _choose(env, "(Hero Token)")
    _choose(env, "Sacrifice Hero Token")
    text = _advance_quietly(env, lambda d: "last known characteristics" in d.text).text
    assert "last known characteristics: Hero Token; creature — Hero Wizard;" in text
    assert "granted ‘Whenever you cast a noncreature spell," in text
    assert "granted ‘Whenever you draw your third card each turn," in text
    assert not _RUST_DEBUG.search(text)


def test_waiting_mana_trigger_reaches_text() -> None:
    """Molten Tide's "whenever you tap a Mountain for mana" waits as delayed
    event 9; capture admission must accept it and the text names it."""
    deck = {"Mountain": 24, "Pyre Rhymer": 16}
    players = [managym.PlayerConfig(name, deck) for name in ("a", "b")]
    env = managym.Env(seed=100)
    obs, _ = env.reset(managym.GameSetup(players, mana_payment=("auto", "auto")))
    rng = random.Random(100)
    for _ in range(400):
        frames = json.loads(obs.continuation_json())
        if any(frame["kind"] == 10 and frame["decision"] == 9 for frame in frames):
            break
        actions = obs.action_space.actions
        casts = [
            i
            for i, action in enumerate(actions)
            if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
        ]
        obs, *_ = env.step(rng.choice(casts) if casts else rng.randrange(len(actions)))
    else:
        pytest.fail("Molten Tide's trigger never waited")
    text = capture_text_decision(env).text
    assert "waits for its controller to tap a matching permanent for mana" in text
    assert "Whenever you tap a Mountain land for mana, Add {R}." in text


def test_crew_finish_is_visible_next_to_further_taps() -> None:
    env = priority_root((), ("Cultivator's Caravan", "Hill Giant", "Gray Ogre"))
    _choose(env, "Activate ability of")
    _choose(env, "Tap Hill Giant to crew")
    actor = env.current_agent_index()
    decision = env.decision(actor)
    assert decision is not None
    assert {offer.label for offer in decision.offers} == {
        "Finish crewing",
        "Tap Gray Ogre to crew",
    }
    pending = env.observation_for_player(actor)
    assert all(not p.tapped for p in pending.agent_permanents)
    assert "Hill Giant will tap when you finish" in capture_text_decision(env).text
    _choose(env, "Finish crewing")
    obs = env.observation_for_player(actor)
    assert len(obs.stack_objects) == 1
    assert [p.characteristics.name for p in obs.agent_permanents if p.tapped] == [
        "Hill Giant"
    ]


def test_copy_order_reaches_text_and_packed_policy_input() -> None:
    env = priority_root(
        ("Lightning Bolt",),
        ("Mountain", "Gray Ogre", "Gray Ogre", "Hill Giant"),
        opponent=("Mirrorwing Dragon",),
    )
    _choose(env, "Cast ")
    _choose(env, "Mirrorwing Dragon")
    for _ in range(4):
        decision = capture_text_decision(env)
        if "Stage: order spell copies." in decision.text:
            break
        if any("Pay the cost" in a.description for a in decision.actions):
            _choose(env, "Pay the cost")
        else:
            _choose(env, "Pass priority")
    else:
        raise AssertionError("copy order was not offered")
    assert "order spell copies" in decision.text
    assert "Resolve the copy targeting Gray Ogre next" in decision.text
    assert "Resolve the copy targeting Hill Giant next" in decision.text
    actor = env.current_agent_index()
    subjects = json.loads(env.decision_offer_subjects_json(actor))
    ogres = [
        choices[0]["object"]["display_id"]
        for choices in subjects
        if choices[0]["object"]["label"] == "Gray Ogre"
    ]
    assert len(ogres) == 2

    def choose_recipient(branch: managym.Env, display_id: int) -> None:
        subjects = json.loads(branch.decision_offer_subjects_json(actor))
        index = next(
            index
            for index, choices in enumerate(subjects)
            if choices[0]["object"]["display_id"] == display_id
        )
        offer = capture_text_decision(branch)
        submit_response(branch, offer, offer.actions[index].reference)

    stack = env.observation_for_player(actor).stack_objects
    results: list[tuple[str, str]] = []
    frame_hashes: list[str] = []
    legacy_hashes: list[str] = []
    for order in (ogres, ogres[::-1]):
        branch = env.snapshot().restore()
        for recipient in order:
            choose_recipient(branch, recipient)
        branch = branch.snapshot().restore()
        partial = capture_text_decision(branch)
        assert render_decision(partial.capture_json).text == partial.text
        [prefix] = [
            line
            for line in partial.text.splitlines()
            if line.startswith("Ordered copy recipients: ")
        ]
        assert len(re.findall(r"P\d+ \(Gray Ogre\)", prefix)) == 2
        assert len(partial.actions) == 1
        results.append((prefix, partial.actions[0].description))
        view = decision_surface_view(branch, actor)["decision_context"]
        assert [recipient["display_id"] for recipient in view["copy_order"]] == order
        other = decision_surface_view(branch, 1 - actor)["decision_context"]
        assert "copy_order" not in other
        obs = branch.observation_for_player(actor)
        assert [item.stack_object_id for item in obs.stack_objects] == [
            item.stack_object_id for item in stack
        ]
        current = recorded_viewer_frame(
            {"match_id": "mirrorwing", "viewer_frame_version": VIEWER_FRAME_VERSION},
            obs,
            branch,
            revision=2,
        )
        assert [
            recipient["subject"]
            for recipient in current["projection"]["decision_context"]["copy_order"]
        ] == [recipient["subject"] for recipient in view["copy_order"]]
        assert current["projection"]["opponent"]["hand"] == []
        frame_hashes.append(current["frame_hash"])
        legacy = recorded_viewer_frame(
            {"match_id": "mirrorwing"}, obs, branch, revision=2
        )
        assert "decision_context" not in legacy["projection"]
        legacy_hashes.append(legacy["frame_hash"])
    assert frame_hashes[0] != frame_hashes[1]
    assert legacy_hashes[0] == legacy_hashes[1]
    assert results[0][0] != results[1][0]
    assert results[0][1] == results[1][1]
    batch = managym.encode_observation_batch([obs], managym.ObservationLayout())
    assert batch.action_counts == [1]
    assert (
        managym.ObservationBatch.from_bytes(batch.to_bytes()).tables() == batch.tables()
    )


def test_a_partly_ordered_library_bottom_reaches_text() -> None:
    deck = {"Island": 30, "Stock Up": 10}
    env = managym.Env(seed=0)
    env.reset([managym.PlayerConfig("a", deck), managym.PlayerConfig("b", deck)])
    placed = 0
    for _ in range(200):
        decision = capture_text_decision(env)
        picked = next(
            (
                action
                for action in decision.actions
                if action.description.startswith(("Play", "Tap", "Cast", "Select"))
            ),
            decision.actions[0],
        )
        submit_response(env, decision, picked.reference)
        placed += "next on the bottom" in picked.description
        if placed == 3:
            break
    assert placed == 3


def test_telepathy_hand_capture_and_deck_evidence_survive_replay() -> None:
    env = managym.Env(seed=23, skip_trivial=False)
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [
                managym.PlayerConfig(
                    "viewer", {"Plains": 38, "Telepathy": 1, "Disenchant": 1}
                ),
                managym.PlayerConfig("owner", {"Island": 40}),
            ],
            decklists="closed",
        ),
    )
    assert actor == 0

    def visible_hand(branch: managym.Env, viewer: int) -> list[int]:
        return [
            card.id
            for card in branch.observation_for_player(viewer).opponent_cards
            if card.zone == managym.ZoneEnum.HAND
        ]

    before = env.snapshot()
    assert visible_hand(before.restore(), actor) == []
    assert env.known_decklist(actor).known_main == {}
    env.scenario_force_card_in_hand(actor, "Disenchant")
    for _ in range(2):
        env.scenario_force_battlefield(actor, "Plains")
    env.scenario_force_battlefield(actor, "Telepathy")
    env.scenario_refresh()

    exposed = visible_hand(env, actor)
    assert len(exposed) == 7
    assert visible_hand(env, 1 - actor) == []
    capture = capture_text_decision(env)
    payload = json.loads(capture.capture_json)
    assert payload["opponent_hand"] == exposed
    assert "Island" in capture.text
    payload["opponent_hand"] = exposed[:-1]
    with pytest.raises(TextEncodingError, match="opponent hand identity"):
        render_decision(_redigest(payload))
    inspected = decision_surface_view(env, actor)["agent"]["inspected"]
    assert [card["id"] for card in inspected if card["zone"] == "HAND"] == exposed

    revealed = env.snapshot()
    final: list[str] = []
    for branch in (env, revealed.restore()):
        _choose(branch, "(Disenchant)")
        _choose(branch, "Telepathy")
        for _ in range(6):
            if not visible_hand(branch, actor):
                break
            choice = capture_text_decision(branch)
            if any("Pay the cost" in action.description for action in choice.actions):
                _choose(branch, "Pay the cost")
            else:
                _choose(branch, "Pass priority")
        assert visible_hand(branch, actor) == []
        known = branch.known_decklist(actor)
        assert known.known_main == {"Island": 7}
        with pytest.raises(managym.AgentError, match="needs 7 copies of Island"):
            branch.hypothesize_decklist(known, managym.Deck({"Forest": 40}), 42)
        final.append(branch.state_digest())
    assert final[0] == final[1]


def test_native_decision_demo_retains_alternatives_targets_and_history(
    tmp_path: Path,
) -> None:
    run_demo(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    counts = summary["legal_alternatives_executed_and_replayed"]
    assert all(
        counts[name] >= 2
        for name in (
            "priority",
            "target",
            "combat",
            "blockers",
            "selection",
            "mode",
            "optional_payment",
        )
    )
    assert summary["announced_targets_on_stack"]
    assert summary["captured_continuations_and_text_distinct"]
    assert summary["equal_current_state_distinct_history"]
    assert summary["expired_history_links_explicit"]
    left = (tmp_path / "payment_left/prompt.txt").read_text()
    right = (tmp_path / "payment_right/prompt.txt").read_text()
    assert "Selected targets in order:" in left and left != right
    blockers = (tmp_path / "blockers/prompt.txt").read_text()
    actions = blockers.split("Legal actions:\n", 1)[1]
    assert "Do not block with" in actions and "Block " in actions
    assert "; declaration" not in actions
    assert "; mode none" not in actions and "; ability none" not in actions
    assert "Source: none" not in blockers and "Chosen mode: none" not in blockers
    assert "power/toughness unavailable" not in blockers
    assert "power/toughness 2/2" in blockers
    modes = (tmp_path / "mode/prompt.txt").read_text().split("Legal actions:\n", 1)[1]
    assert counts["mode"] == 2
    assert "mode 1" in modes and "gets -1/-1" in modes
    assert "mode 2" in modes and "+1/+1 counters" in modes
    assert "kicker {4}" in (tmp_path / "optional_payment/prompt.txt").read_text()


def test_hidden_hand_permutations_do_not_change_input_or_text() -> None:
    env = priority_root(("Lightning Bolt", "Lightning Bolt"), ("Mountain", "Gray Ogre"))
    initial = capture_text_decision(env, history_capacity=32)
    actor = DecisionInput.model_validate_json(initial.capture_json).observation.viewer
    changed = 0
    for seed in range(8):
        branch = env.clone_env()
        before = branch.state_digest()
        branch.determinize(seed, actor)
        changed += branch.state_digest() != before
        decision = capture_text_decision(branch, history_capacity=32)
        assert decision.capture_json == initial.capture_json
        assert decision.text == initial.text
    assert changed > 0


def test_reset_and_offline_capture_cannot_execute() -> None:
    env = managym.Env(seed=23, skip_trivial=False)
    players = [managym.PlayerConfig(name, {"Mountain": 40}) for name in ("a", "b")]
    env.reset(players)
    decision = capture_text_decision(env)
    assert "Keep hand" in decision.text and "Mulligan" in decision.text
    env.reset(players)
    assert capture_text_decision(env).capture_digest == decision.capture_digest
    before = env.state_digest()
    with pytest.raises(SemanticContractError, match="reset"):
        submit_response(env, decision, "A0")
    with pytest.raises(SemanticContractError, match="no live origin"):
        submit_response(env, render_decision(decision.capture_json), "A0")
    assert env.state_digest() == before


def test_opening_capture_renders_bottom_order_and_pregame_entry() -> None:
    env = managym.Env(seed=23)
    env.reset(
        [
            managym.PlayerConfig(seat, {"Leyline Axe": 20, "Plains": 20})
            for seat in ("a", "b")
        ]
    )
    env.step(1)  # First seat mulligans.
    env.step(0)  # Second seat keeps.
    bottom = capture_text_decision(env)
    assert "1 card left to bottom" in bottom.text
    assert "active target clause" not in bottom.text
    assert len(bottom.actions) == 2
    active = env.decision(0)
    assert active is not None
    assert sum(1 + len(offer.aliases) for offer in active.offers) == 7
    env.step(0)  # Choose the exact bottom card.
    env.step(0)  # Keep the redraw.
    entry = capture_text_decision(env)
    assert "taking opening actions" in entry.text
    assert "Begin with Leyline Axe on the battlefield" in entry.text
    assert "Finish opening-hand actions" in entry.text


def test_opening_capture_renders_the_gemstone_caverns_exile() -> None:
    env = managym.Env(seed=23)
    env.reset(
        [
            managym.PlayerConfig(seat, {"Gemstone Caverns": 20, "Plains": 20})
            for seat in ("a", "b")
        ]
    )
    env.step(0)  # Both seats keep.
    env.step(0)
    env.step(0)  # The non-starting seat begins with a Caverns.
    exile = capture_text_decision(env)
    assert "exiling a card for an opening action" in exile.text
    submit_response(env, exile, "A0")
    assert "taking opening actions" in capture_text_decision(env).text


def test_entry_replacement_choice_names_the_counter_as_printed() -> None:
    env = managym.Env(seed=23)
    env.reset([managym.PlayerConfig(seat, {"Power Depot": 40}) for seat in ("a", "b")])
    env.step(0)  # Both seats keep.
    env.step(0)
    submit_response(env, capture_text_decision(env), "A0")  # Play the Depot.
    assert "Enter with 1 +1/+1 counter" in capture_text_decision(env).text


def test_complete_prompt_budgets_fail_without_truncation_or_execution() -> None:
    env = priority_root(("Lightning Bolt",), ("Mountain",))
    decision = capture_text_decision(env)
    before = env.state_digest()
    with pytest.raises(RepresentationOverflow):
        capture_text_decision(env, max_bytes=len(decision.text.encode()) - 1)
    with pytest.raises(RepresentationOverflow):
        decision.check_token_budget(lambda text: len(text.split()), 1)
    assert decision.check_token_budget(lambda text: len(text.split()), 100_000) > 1
    assert env.state_digest() == before


@pytest.mark.parametrize(
    "mutation",
    (
        "version",
        "frame_version",
        "extra",
        "unbound",
        "action",
        "overflow_history",
        "digest",
    ),
)
def test_unsupported_or_inconsistent_capture_fails_closed(mutation: str) -> None:
    env = priority_root(("Lightning Bolt",), ("Mountain",))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    if mutation == "version":
        payload["capture_version"] = 999
    elif mutation == "frame_version":
        payload["observation"]["decision"]["schema_version"] += 1
    elif mutation == "extra":
        payload["observation"]["viewer_state"]["agent"]["secret_future_field"] = 1
    elif mutation == "unbound":
        payload["definitions"] = {}
    elif mutation == "action":
        payload["observation"]["viewer_state"]["action_space"]["actions"].pop()
    elif mutation == "overflow_history":
        payload["history"]["capacity"] = 33
    del payload["digest"]
    digest = sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    payload["digest"] = "invalid" if mutation == "digest" else digest
    with pytest.raises(TextEncodingError):
        render_decision(json.dumps(payload))


def test_duplicate_card_choices_have_distinct_aliases_and_commands() -> None:
    # Indistinguishable hand copies fold to one Cast offer with one alias;
    # distinguishable same-named permanents (here, one ready and one summoning
    # sick) stay separate with distinct text aliases and Commands.
    folded = priority_root(
        ("Lightning Bolt", "Lightning Bolt"), ("Mountain", "Mountain")
    )
    folded_decision = capture_text_decision(folded)
    casts = [
        action
        for action in folded_decision.actions
        if action.description.startswith("Cast ")
    ]
    assert len(casts) == 1
    active = folded.decision(0)
    assert active is not None and len(active.offers[0].aliases) == 1

    env = priority_root(
        ("Lightning Bolt",),
        ("Mountain", "Gray Ogre"),
        opponent=("Gray Ogre",),
    )
    _choose(env, "Cast ")
    decision = capture_text_decision(env)
    ogre_targets = [
        action
        for action in decision.actions
        if "Gray Ogre" in action.description
        and action.description.startswith("Target ")
    ]
    assert len(ogre_targets) == 2
    assert ogre_targets[0].description != ogre_targets[1].description
    assert (
        resolve_action(decision, ogre_targets[0].reference).offer_id
        != resolve_action(decision, ogre_targets[1].reference).offer_id
    )


def test_digest_rejects_changed_input_even_when_revision_is_unchanged() -> None:
    env = priority_root(("Lightning Bolt",), ("Mountain",))
    decision = capture_text_decision(env)
    captured = DecisionInput.model_validate_json(decision.capture_json)
    env.scenario_set_life(captured.observation.viewer, 19)
    current = DecisionInput.model_validate_json(capture_text_decision(env).capture_json)
    assert current.observation.revision == captured.observation.revision
    before = env.state_digest()
    with pytest.raises(SemanticContractError, match="stale_capture"):
        submit_response(env, decision, "A0")
    assert env.state_digest() == before


def test_capture_object_key_order_does_not_change_text() -> None:
    env = priority_root(("Lightning Bolt",), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    reordered = json.dumps(json.loads(decision.capture_json), sort_keys=True)
    assert render_decision(reordered).text == decision.text


def test_stack_text_uses_exact_native_links_over_frozen_card_ids() -> None:
    _, env = target_payment_branches()
    decision = capture_text_decision(env)
    submit_response(env, decision, "A0")
    payload = json.loads(capture_text_decision(env).capture_json)
    assert payload["frames"][0]["kind"] == 1
    target = payload["frames"][0]["targets"][0]["reference"]
    assert target["object"] is not None and target["definition"] is not None
    # Retained schema 6 cannot distinguish an expired incarnation from the
    # same physical card's current alias. Current frames deliberately can.
    target["object"] = None
    del payload["digest"]
    payload["digest"] = sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    text = render_decision(json.dumps(payload)).text
    stack = text.split("Stack (native order, top to bottom):\n", 1)[1].split("\n\n", 1)[
        0
    ]
    assert "no current object link" in stack
    assert "targets clause 1: D" in stack


def test_ally_restricted_mana_is_not_described_as_lesson_mana() -> None:
    env = priority_root((), ("Jasmine Dragon Tea Shop",), mana_floats="all")
    decision = capture_text_decision(env)
    tap = next(
        a
        for a in decision.actions
        if "Tap Jasmine Dragon Tea Shop for any color" in a.description
    )
    assert "Activate ability" not in tap.description
    submit_response(env, decision, tap.reference)
    modes = capture_text_decision(env)
    green = next(a for a in modes.actions if "Add {G}" in a.description)
    submit_response(env, modes, green.reference)
    text = capture_text_decision(env).text
    assert "Restricted mana: W 0, U 0, B 0, R 0, G 1, C 0." in text
    assert "Lesson-only" not in text and "Lesson spending" not in text
    assert "Restricted mana for Ally spells or abilities of Ally sources: G 1." in text


def test_simple_choice_mana_taps_follow_native_description_in_text() -> None:
    env = priority_root(
        ("Youthful Knight",),
        ("Kyoshi Village", "Plains", "Plains", "Plains"),
    )
    _choose(env, "Cast ")
    payment = capture_text_decision(env)
    # The dual reads exactly like the basics beside it.
    assert [a.description for a in payment.actions[:2]] == [
        "Tap for mana P1 (Kyoshi Village). Native description: "
        "Tap Kyoshi Village for {G}/{W}",
        "Tap for mana P2 (Plains). Native description: Tap Plains for {W}",
    ]

    any_color_env = priority_root(
        ("Youthful Knight",),
        ("Hermitic Herbalist", "Plains", "Plains"),
    )
    _choose(any_color_env, "Cast ")
    herbalist = next(
        a
        for a in capture_text_decision(any_color_env).actions
        if "Tap Hermitic Herbalist for any color" in a.description
    )
    assert herbalist.description.startswith("Tap for mana P1 (Hermitic Herbalist). ")


def test_matching_printed_costs_appear_once_on_the_definition() -> None:
    env = priority_root(("Black Sun's Zenith",), ("Gray Ogre",) + ("Swamp",) * 3)
    lines = capture_text_decision(env).text.splitlines()
    for name, copies, mana_value, printed in (
        ("Black Sun's Zenith", 1, 2, "cost {X}{B}{B}"),
        ("Swamp", 3, 0, "no mana cost"),
        ("Gray Ogre", 1, 3, "cost {2}{R}"),
    ):
        occurrences = [
            line for line in lines if re.match(rf"[CP]\d+ \({re.escape(name)}\)", line)
        ]
        [definition] = [line for line in lines if f" — {name}." in line]
        assert len(occurrences) == copies
        for occurrence in occurrences:
            assert f"; mana value {mana_value};" in occurrence
            assert "; cost " not in occurrence and "; no mana cost" not in occurrence
        assert f"; {printed};" in definition

    _choose(env, "Cast ")
    _choose(env, "X = 1")
    decision = capture_text_decision(env)
    stack, _ = _stack_and_continuation(env)
    assert "mana value 3" in stack and "; cost " not in stack
    payload = json.loads(decision.capture_json)
    [spell] = payload["observation"]["viewer_state"]["stack_objects"]
    del spell["x_symbols"]
    legacy = render_decision(_redigest(payload)).text.splitlines()
    [legacy_spell] = [
        line for line in legacy if line.startswith("S1 (Black Sun's Zenith):")
    ]
    assert "; cost " not in legacy_spell
    assert "Black Sun's Zenith. Sorcery; cost {X}{B}{B};" in "\n".join(legacy)


def _viewer_observation(decision: TextDecision) -> managym.Observation:
    source = DecisionInput.model_validate_json(decision.capture_json)
    return managym.Observation.from_json(json.dumps(source.observation.viewer_state))


def test_phyrexian_cost_reaches_observation_text_and_remaining_payment() -> None:
    name = "K'rrik, Son of Yawgmoth"
    printed = "{4}{B/P}{B/P}{B/P}"
    env = priority_root((name,), ("Plains",) * 4)
    priority = capture_text_decision(env)
    assert f"cost {printed}" in priority.text
    card = next(
        card
        for card in _viewer_observation(priority).agent_cards
        if card.characteristics.name == name
    )
    assert card.characteristics.mana_cost.phyrexian == [0, 0, 3, 0, 0]
    assert card.characteristics.mana_cost.mana_value == 7

    _choose(env, "Cast ")
    payment = capture_text_decision(env)
    assert f"remaining cost {printed}" in payment.text
    assert any(
        "Pay 2 life for {B/P}" in action.description for action in payment.actions
    )
    context = decision_surface_view(env, env.current_agent_index())["decision_context"]
    assert context["mana_progress"]["remaining"] == printed
    rows = observation_arrays(ObservationSpace(), env.decision_observation())[
        "relations"
    ]
    announcement = rows[rows[:, column("relations", "frame_kind")] == 4]
    row_kind = announcement[:, column("relations", "kind")]
    assert announcement[
        row_kind == 1, column("relations", "mana_remaining")
    ].tolist() == [7]
    assert (
        announcement[row_kind == 5, column("relations", "hybrid_first")].tolist()
        == [3] * 3
    )
    assert (
        announcement[row_kind == 5, column("relations", "hybrid_second")].tolist()
        == [0] * 3
    )


def test_foretold_card_and_its_permission_reach_only_its_owner() -> None:
    """Text and the policy input show the owner its foretold card and terms; the
    opponent's text, JSON and tensor hold no trace beyond the exile count."""
    env = priority_root(("Sozin's Comet",), ("Mountain", "Mountain"))
    decision = capture_text_decision(env)
    foretell = next(a for a in decision.actions if "Foretell" in a.description)
    submit_response(env, decision, foretell.reference)

    owner = capture_text_decision(env)
    assert "foretold, face down" in owner.text
    assert "may be cast from exile by You: cast for {2}{R}, only after turn" in (
        owner.text
    )
    space = ObservationSpace(ObservationConfig())
    owner_rows = observation_arrays(space, _viewer_observation(owner))["agent_cards"]
    assert owner_rows[:, CARD_PERMISSION_INDEX + 11].sum() == 1

    pass_priority = next(a for a in owner.actions if "Pass" in a.description)
    submit_response(env, owner, pass_priority.reference)
    opponent = capture_text_decision(env)
    # The opponent's deck holds Comets too; none of the owner's may show.
    assert not any(
        "(Sozin's Comet)" in line and "owner Opponent" in line
        for line in opponent.text.splitlines()
    )
    assert "foretold" not in opponent.text
    observation = _viewer_observation(opponent)
    assert all(
        card.characteristics.name != "Sozin's Comet"
        for card in observation.opponent_cards
    )
    assert observation.opponent.zone_counts[5] == 1
    encoded = observation_arrays(space, observation)
    for key in ("agent_cards", "opponent_cards"):
        assert not encoded[key][:, CARD_PERMISSION_INDEX].any()


def test_a_cast_grant_names_its_source_permanent_by_its_viewer_id() -> None:
    """Azula's grant on the card she exiled names her battlefield row: the
    permission's source is her permanent's viewer id, as on every other row."""
    env = priority_root(
        ("Azula, Cunning Usurper",),
        ("Swamp", "Swamp", "Swamp", "Island", "Island"),
        opponent=("Gray Ogre",),
    )
    for _ in range(12):
        decision = capture_text_decision(env)
        if "while they control" in decision.text:
            break
        action = next(
            (a for a in decision.actions if "Pass" not in a.description),
            decision.actions[0],
        )
        submit_response(env, decision, action.reference)
    else:
        raise AssertionError("Azula's grant never appeared")
    grant = re.search(r"while they control (P\d+) \(([^)]*)\)", decision.text)
    assert grant is not None, decision.text
    assert grant[2] == "Azula, Cunning Usurper"
    assert re.search(
        rf"^{grant[1]} \(Azula, Cunning Usurper\)", decision.text, re.MULTILINE
    )


def test_flameshape_cards_show_face_down_with_their_condition() -> None:
    """With a Wizard in play, Flameshape's caster sees the exiled cards as face
    down (not foretold) with the grant's condition; the opponent sees neither."""
    env = priority_root(
        ("Gandalf, Goblins' Bane",),
        ("Gandalf, Goblins' Bane", "Mountain", "Mountain"),
    )
    decision = capture_text_decision(env)
    flameshape = next(a for a in decision.actions if "Flameshape" in a.description)
    submit_response(env, decision, flameshape.reference)
    for _ in range(8):
        decision = capture_text_decision(env)
        if "face down in exile" in decision.text:
            break
        pass_priority = next(a for a in decision.actions if "Pass" in a.description)
        submit_response(env, decision, pass_priority.reference)
    face_down = [
        line
        for line in decision.text.splitlines()
        if "; face down in exile (hidden from players who cannot look at it)" in line
    ]
    assert len(face_down) == 2
    assert all("only if you control a Wizard" in line for line in face_down)
    assert "foretold" not in decision.text

    pass_priority = next(a for a in decision.actions if "Pass" in a.description)
    submit_response(env, decision, pass_priority.reference)
    opponent = capture_text_decision(env)
    observation = _viewer_observation(opponent)
    assert (
        observation.agent.player_index
        != _viewer_observation(decision).agent.player_index
    )
    assert "face down" not in opponent.text


@pytest.mark.parametrize(
    "config",
    [
        ObservationConfig(max_facts=256),
        ObservationConfig(),
    ],
    ids=["256-facts", "default"],
)
def test_once_each_turn_use_reaches_text_and_the_policy_input(
    config: ObservationConfig,
) -> None:
    """Barrels' once-each-turn mana ability, once used, is in the text and in
    its permanent column of the policy input at either fact capacity."""
    env = priority_root(
        (), ("Barrels of Blasting Jelly", "Mountain"), mana_floats="all"
    )
    decision = capture_text_decision(env)
    barrels = next(
        a
        for a in decision.actions
        if "Barrels of Blasting Jelly" in a.description and "Activate" in a.description
    )
    submit_response(env, decision, barrels.reference)
    while (
        "once-each-turn abilities used this turn 1"
        not in (decision := capture_text_decision(env)).text
    ):
        submit_response(env, decision, decision.actions[0].reference)

    observation = _viewer_observation(decision)
    space = ObservationSpace(config)
    encoded = observation_arrays(space, observation)
    row = next(
        index
        for index, permanent in enumerate(observation.agent_permanents)
        if permanent.once_each_turn_used
    )
    assert encoded["agent_permanents"][row, PERMANENT_ONCE_EACH_TURN_INDEX] == 1


def _redigest(payload: dict[str, object]) -> str:
    payload.pop("digest")
    payload["digest"] = sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    return json.dumps(payload)


def test_printed_zero_and_costs_specific_to_an_occurrence_remain_visible() -> None:
    env = priority_root((), ("Swamp", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    swamp, ogre = payload["observation"]["viewer_state"]["agent_permanents"]
    # Exercise the two meanings of the same zero-valued occurrence payload.
    payload["definitions"][str(swamp["registry_key"])]["mana_cost"] = swamp["card"][
        "mana_cost"
    ]
    ogre["card"]["mana_cost"] = {"cost": [0, 0, 1, 0, 0, 0], "mana_value": 1}
    lines = render_decision(_redigest(payload)).text.splitlines()
    [swamp_definition] = [line for line in lines if " — Swamp." in line]
    [swamp_line] = [line for line in lines if line.startswith("P1 (Swamp)")]
    [ogre_line] = [line for line in lines if line.startswith("P2 (Gray Ogre)")]
    assert "; cost {0};" in swamp_definition and "; cost " not in swamp_line
    assert "; cost {B}; mana value 1;" in ogre_line

    ogre["registry_key"] = -1
    ogre["card"]["registry_key"] = -1
    text = render_decision(_redigest(payload)).text
    [unbound] = [
        line for line in text.splitlines() if line.startswith("P2 (Gray Ogre)")
    ]
    assert unbound.startswith("P2 (Gray Ogre):") and "; cost {B};" in unbound


def test_effect_derived_characteristics_appear_only_when_present() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    mountain, ogre = payload["observation"]["viewer_state"]["agent_permanents"]
    assert render_decision(_redigest(json.loads(decision.capture_json))).text == (
        decision.text
    )
    ogre |= {"counters": {"stun": 2}}
    mountain |= {
        "attached_to": ogre["id"],
        "name": "Citizen",
        "creature_types": ["Citizen"],
        "is_granted_land": True,
    }
    text = render_decision(_redigest(payload)).text
    before = decision.text.splitlines()
    after = text.splitlines()
    changed = [(old, new) for old, new in zip(before, after) if old != new]
    assert len(before) == len(after) and len(changed) == 2
    (mountain_before, mountain_after), (ogre_before, ogre_after) = changed
    assert mountain_after == mountain_before.replace(
        "; timestamp rank",
        "; attached to P2 (Gray Ogre); name set to Citizen; creature types set to"
        " Citizen; land through an effect; timestamp rank",
    )
    assert ogre_after == ogre_before.replace(
        "; timestamp rank",
        "; stun counters 2; timestamp rank",
    )


def test_stack_text_states_announced_x_only_when_present() -> None:
    _, env = target_payment_branches()
    submit_response(env, capture_text_decision(env), "A0")
    decision = capture_text_decision(env)
    assert "X = " not in decision.text
    payload = json.loads(decision.capture_json)
    payload["observation"]["viewer_state"]["stack_objects"][0]["x"] = 3
    stack = render_decision(_redigest(payload)).text.split(
        "Stack (native order, top to bottom):\n", 1
    )[1]
    assert stack.startswith("S1") and "; X = 3" in stack.split("\n", 1)[0]


def test_stack_text_states_granted_spell_keywords_only_when_present() -> None:
    _, env = target_payment_branches()
    submit_response(env, capture_text_decision(env), "A0")
    decision = capture_text_decision(env)
    assert "granted keywords" not in decision.text
    payload = json.loads(decision.capture_json)
    keywords = {name: name == "lifelink" for name in KEYWORD_NAMES[:KEYWORD_COLUMNS]}
    payload["observation"]["viewer_state"]["stack_objects"][0]["granted_keywords"] = (
        keywords
    )
    stack = render_decision(_redigest(payload)).text.split(
        "Stack (native order, top to bottom):\n", 1
    )[1]
    assert "; granted keywords lifelink" in stack.split("\n", 1)[0]


def test_continuation_text_states_announcing_only_when_present() -> None:
    env = priority_root(("Gray Ogre",), ())
    decision = capture_text_decision(env)
    assert "Announcing" not in decision.text
    payload = json.loads(decision.capture_json)
    payload["continuation"]["announcing"] = "activated_ability"
    text = render_decision(_redigest(payload)).text
    assert (
        "Announcing this activated ability: it is on the stack until its costs are paid."
        in text.split("Current continuation:\n", 1)[1].splitlines()
    )


def _choose(env: managym.Env, wording: str) -> None:
    """Submit the unique action whose description contains `wording`."""
    decision = capture_text_decision(env)
    [action] = [action for action in decision.actions if wording in action.description]
    assert f"{action.reference} — {action.description}" in decision.text
    submit_response(env, decision, action.reference)


def _replay_text_choice(root: managym.Env, reference: str) -> managym.Env:
    """Play one offer on two forks and verify replay, stale rejection and isolation."""
    before = root.state_digest()
    branch, replay = root.clone_env(), root.clone_env()
    decision = capture_text_decision(branch)
    result = submit_response(branch, decision, reference)
    assert submit_response(replay, capture_text_decision(replay), reference) == result
    after = branch.state_digest()
    assert after == replay.state_digest()
    with pytest.raises(SemanticContractError, match="stale_capture"):
        submit_response(branch, decision, reference)
    assert branch.state_digest() == after
    assert root.state_digest() == before
    return branch


def _stack_and_continuation(env: managym.Env) -> tuple[str, list[str]]:
    text = capture_text_decision(env).text
    stack = text.split("Stack (native order, top to bottom):\n", 1)[1]
    continuation = text.split("Current continuation:\n", 1)[1].split("\n\n", 1)[0]
    return stack.split("\n", 1)[0], continuation.splitlines()


def test_esper_origins_text_follows_the_spell_onto_its_saga_face() -> None:
    env = priority_root(("Esper Origins",), ("Forest",) * 6)
    for from_graveyard in (False, True):
        _choose(env, "Cast ")
        stack, _ = _stack_and_continuation(env)
        assert "; cost " not in stack and "mana value 2" in stack
        assert ("; cast from graveyard" in stack) == from_graveyard
        assert ("; cast with flashback" in stack) == from_graveyard
        _choose(env, "Pass priority")
        _choose(env, "Pass priority")
        _choose(env, "Decline / finish")
        # Surveil kept both cards. Choose their order before resolution resumes.
        for _ in range(2):
            decision = capture_text_decision(env)
            assert decision.actions[0].description.startswith("Select ")
            submit_response(env, decision, decision.actions[0].reference)

    saga = next(
        line
        for line in capture_text_decision(env).text.splitlines()
        if "(Summon: Esper Maduin)" in line and "summoning sick" in line
    )
    assert "mana value 2;" in saga
    assert "finality counters 1; lore counters 1;" in saga


def test_steel_hellkite_announces_x_and_shows_its_combat_hit_on_the_stack() -> None:
    env = priority_root((), ("Steel Hellkite", "Mountain"))
    for _ in range(20):
        obs = env.observation_for_player(0)
        if obs.opponent.life < 20:
            break
        decision = capture_text_decision(env, history_capacity=0)
        attack = next(
            (a for a in decision.actions if a.description.startswith("Attack with")),
            None,
        )
        action = attack or next(
            a for a in decision.actions if a.description == "Pass priority"
        )
        submit_response(env, decision, action.reference)
    assert obs.opponent.life == 15
    _choose(env, "Activate ability")
    announcement = capture_text_decision(env, history_capacity=0)
    assert any("X = 1" in a.description for a in announcement.actions)
    zero = next(a for a in announcement.actions if "X = 0" in a.description)
    submit_response(env, announcement, zero.reference)

    assert (
        "source dealt combat damage to seat 1 this turn"
        in capture_text_decision(env, history_capacity=0).text
    )
    for viewer in (0, 1):
        obs = env.observation_for_player(viewer)
        restored = managym.Observation.from_json(obs.toJSON())
        assert restored.stack_objects[0].combat_damage_to_players == [1]
        (entry,) = decision_surface_view(env, viewer)["stack_objects"]
        assert entry["combat_damage_to_players"] == [1]
        row = observation_arrays(ObservationSpace(), restored)["stack"][0]
        assert row[column("stack", "combat_damage_to_me")] == (viewer == 1)


def test_prepare_spell_identity_does_not_imply_mana_was_spent_to_cast() -> None:
    """Text and Academy show two prepare spells, but only the original spent mana."""
    env = priority_root(
        ("Konstrari Improviser",),
        ("Forest",) * 3 + ("Mountain",) * 3 + ("Codie, Ravenous Codex",),
    )
    _choose(env, "Cast C1 (Konstrari Improviser)")
    _choose(env, "Tap for mana P1 (Forest)")
    _choose(env, "Tap for mana P2 (Forest)")
    _choose(env, "Pass priority")
    _choose(env, "Pass priority")
    _choose(env, "Cast C1 (Soul Tether)")
    _choose(env, "Pay the offered cost")
    _choose(env, "Pass priority")
    _choose(env, "Pass priority")
    text = capture_text_decision(env).text
    stack = text.split("Stack (native order, top to bottom):\n", 1)[1].split("\n\n")[0]
    tethers = [line for line in stack.splitlines() if "(Soul Tether)" in line]
    assert len(tethers) == 2
    assert all("; prepare spell" in line for line in tethers)
    assert ["mana to cast" in line for line in tethers] == [False, True]
    entries = decision_surface_view(env, 0)["stack_objects"]
    assert [entry["from_prepared"] for entry in entries] == [True, True]
    assert [entry.get("mana_spent", 0) for entry in entries] == [0, 3]


def test_a_taken_optional_cost_is_named_for_what_the_card_offers() -> None:
    """`kicked` records bargain too; the text says which cost was taken."""
    env = priority_root(("Archon's Glory",), ("Gray Ogre", "Prophetic Prism", "Plains"))
    _choose(env, "Cast")
    _, continuation = _stack_and_continuation(env)
    assert continuation[0] == (
        "Stage: additional cost. Choose whether to bargain: sacrifice an "
        "artifact, enchantment or token as you cast this spell."
    )
    _choose(env, "Bargain: sacrifice an artifact, enchantment or token")
    relations = capture_text_decision(env).text
    assert "; bargain included" in relations and "kicker included" not in relations
    _choose(env, "Target")
    _choose(env, "Sacrifice Prophetic Prism (bargain)")
    _choose(env, "Pay the offered cost")
    stack, _ = _stack_and_continuation(env)
    assert stack.startswith("S1") and "; bargained;" in stack
    assert "kicked" not in stack

    env = priority_root(("Burst Lightning",), ("Mountain",) * 5)
    _choose(env, "Cast")
    _, continuation = _stack_and_continuation(env)
    assert continuation[0] == (
        "Stage: additional cost. Choose whether to pay the kicker cost."
    )
    _choose(env, "Pay the offered cost")
    assert "; kicker included" in capture_text_decision(env).text


def test_a_chosen_sacrifice_is_committed_once_and_not_already_paid() -> None:
    env = priority_root((), ("Hungry Ghoul", "Gray Ogre", "Swamp", "Plains"))
    _choose(env, "Activate ability")
    _choose(env, "Sacrifice Gray Ogre")
    _, continuation = _stack_and_continuation(env)
    assert (
        "Committed to this cost: Gray Ogre, sacrificed when the payment completes."
        in continuation
    )
    assert any(
        "A chosen sacrifice leaves when the payment completes" in line
        for line in continuation
    )
    # One line names the Ogre; it is neither paid nor listed a second time.
    assert sum("Gray Ogre" in line for line in continuation) == 1
    assert not any(
        line.startswith(("Already paid", "Reserved sacrifice")) for line in continuation
    )


def _single_changed_line(before: str, after: str) -> str:
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    assert len(before_lines) == len(after_lines)
    changed = [new for old, new in zip(before_lines, after_lines) if old != new]
    assert len(changed) == 1
    return changed[0]


def test_face_down_card_text_appears_only_when_present() -> None:
    env = priority_root(("Gray Ogre",), ())
    decision = capture_text_decision(env)
    assert "face down" not in decision.text
    payload = json.loads(decision.capture_json)
    payload["observation"]["viewer_state"]["agent_cards"][0]["face_down"] = True
    line = _single_changed_line(decision.text, render_decision(_redigest(payload)).text)
    assert "face down" in line


def test_drawn_this_turn_reaches_python_json_and_semantic_text() -> None:
    env = sylvan_library_draw_root()
    decision = capture_text_decision(env)
    obs = _viewer_observation(decision)
    hand = [card for card in obs.agent_cards if card.zone == managym.ZoneEnum.HAND]
    [held] = [card for card in hand if not card.drawn_this_turn]
    assert sum(card.drawn_this_turn for card in hand) == 3
    assert (
        sum(
            "; drawn this turn;" in line
            for line in decision.text.splitlines()
            if "; zone hand;" in line
        )
        == 3
    )
    held.drawn_this_turn = True
    assert held.drawn_this_turn


def test_put_into_graveyard_this_turn_text_distinguishes_arrival_origin() -> None:
    env = priority_root(("Gray Ogre",), ())
    decision = capture_text_decision(env)
    assert "put into the graveyard" not in decision.text

    payload = json.loads(decision.capture_json)
    card = payload["observation"]["viewer_state"]["agent_cards"][0]
    card["put_into_graveyard_this_turn"] = True
    line = _single_changed_line(decision.text, render_decision(_redigest(payload)).text)
    assert "; put into the graveyard this turn;" in line
    assert "from the battlefield" not in line

    card["from_battlefield_this_turn"] = True
    line = _single_changed_line(decision.text, render_decision(_redigest(payload)).text)
    assert "; put into the graveyard from the battlefield this turn;" in line
    assert "; put into the graveyard this turn;" not in line

    card["discarded_this_turn"] = True
    line = _single_changed_line(decision.text, render_decision(_redigest(payload)).text)
    assert (
        "; put into the graveyard from the battlefield this turn; discarded this turn;"
        in line
    )


def test_discarded_graveyard_card_is_distinct_from_the_resolved_spell() -> None:
    env = priority_root(
        ("Thrill of Possibility", "Spider-Islanders"), ("Mountain",) * 4
    )
    owner = env.current_agent_index()
    _choose(env, "Thrill of Possibility")
    _choose(env, "Spider-Islanders")
    for _ in range(2):
        _choose(env, "Pass priority")

    decision = capture_text_decision(env)
    obs = _viewer_observation(decision)
    graveyard = {
        card.characteristics.name: card
        for card in obs.agent_cards
        if card.zone == managym.ZoneEnum.GRAVEYARD
    }
    islanders = graveyard["Spider-Islanders"]
    thrill = graveyard["Thrill of Possibility"]
    assert all(
        card.put_into_graveyard_this_turn and not card.from_battlefield_this_turn
        for card in (islanders, thrill)
    )
    assert islanders.discarded_this_turn
    assert not thrill.discarded_this_turn
    for card in (islanders, thrill):
        [line] = [
            line
            for line in decision.text.splitlines()
            if f"({card.characteristics.name}) [" in line
            and "; zone graveyard;" in line
        ]
        assert "; put into the graveyard this turn;" in line
        assert ("; discarded this turn;" in line) == card.discarded_this_turn

    thrill.discarded_this_turn = True
    assert thrill.discarded_this_turn

    advance_to_next_turn(env)
    later = env.observation_for_player(owner)
    [older_islanders] = [card for card in later.agent_cards if card.id == islanders.id]
    assert older_islanders.zone == managym.ZoneEnum.GRAVEYARD
    assert not older_islanders.discarded_this_turn


def test_a_transformed_cecil_token_copy_is_named_by_its_shown_face() -> None:
    """Ember Island Production copies Cecil; the token attacks and transforms."""
    env = priority_root(
        ("Ember Island Production",), ("Island",) * 5 + ("Cecil, Dark Knight",)
    )
    owner = env.current_agent_index()
    env.scenario_clear_hand(1 - owner)
    env.scenario_set_life(owner, 12)
    env.scenario_refresh()
    for wording in ("Cast", "mode 1", "(Cecil, Dark Knight)"):
        _choose(env, wording)

    # Next turn the token (not the original) attacks; its 4 damage drops the
    # controller to 8, at most half of 20, so the token transforms.
    # The text glossary already lists both faces before it transforms.
    obs = env.observation_for_player(env.current_agent_index())
    for _ in range(120):
        tokens = {
            permanent.id: permanent
            for permanent in obs.agent_permanents + obs.opponent_permanents
            if permanent.is_token
        }
        if any(token.back_face_up for token in tokens.values()):
            break
        [index] = [
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
            or (
                action.action_type == managym.ActionEnum.DECLARE_ATTACKER
                and action.declared == (action.focus[0] in tokens)
            )
        ]
        obs, *_ = env.step(index)
    else:
        pytest.fail("the token copy never transformed")

    decision = capture_text_decision(env)
    match = re.search(
        r"^P\d+ \(Cecil, Redeemed Paladin\) \[D\d+\]:.*$", decision.text, re.M
    )
    assert match is not None, decision.text
    token = match[0]
    assert "power/toughness 4/4" in token and "transformed 1" in token
    assert "token yes" in token
    assert "expired object" not in decision.text
    for name in ("Cecil, Dark Knight", "Cecil, Redeemed Paladin"):
        assert re.search(rf"^D\d+ — {re.escape(name)}\.", decision.text, re.M)


def test_an_effect_outlives_the_spell_that_exiled_itself() -> None:
    env = priority_root(("Morningtide's Light",), ("Plains",) * 4)
    for wording in ("Cast", "Pass priority", "Pass priority"):
        _choose(env, wording)
    text = capture_text_decision(env).text
    effect = re.search(r"^Effect 1: .*\(from (D\d+)\).*$", text, re.M)
    assert effect is not None and "exact source" not in effect[0], text
    assert f"\n{effect[1]} — Morningtide's Light." in text


def test_a_departed_attacking_token_stays_named_in_combat_history() -> None:
    env = priority_root(
        ("Join the Dance", "Pyroclasm"), ("Plains", "Forest", "Mountain") * 2
    )
    player = env.current_agent_index()
    _choose(env, "(Join the Dance)")
    for _ in range(80):
        obs = env.observation_for_player(player)
        dead = obs.opponent.combat_damage_sources and not any(
            p.is_token for p in obs.agent_permanents
        )
        if dead:
            break
        decision = capture_text_decision(env)
        hit = obs.opponent.life < 20
        wanted = "(Pyroclasm)" if hit else "Attack with"
        action = next(
            (a for a in decision.actions if wanted in a.description),
            next(
                (a for a in decision.actions if a.description == "Pass priority"),
                decision.actions[0],
            ),
        )
        submit_response(env, decision, action.reference)
    text = capture_text_decision(env).text
    assert re.search(r"^Dealt combat damage this turn by D\d+ ", text, re.M), text


def test_a_shockland_states_its_life_price_and_which_land_is_asking() -> None:
    env = priority_root(("Blood Crypt",), ())
    _choose(env, "(Blood Crypt)")
    assert "Pay 2 life for Blood Crypt, or decline." in capture_text_decision(env).text


def _card_line(text: str, alias: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(f"{alias} ("))


def _foretell(env: managym.Env) -> None:
    decision = capture_text_decision(env)
    foretell = next(a for a in decision.actions if "Foretell" in a.description)
    submit_response(env, decision, foretell.reference)


def test_foretell_is_an_ability_offer_naming_the_card() -> None:
    env = priority_root(("Sozin's Comet",), ("Mountain",) * 6)
    actions = capture_text_decision(env).text.split("Legal actions:\n", 1)[1]
    assert actions.splitlines() == [
        "A0 — Cast C1 (Sozin's Comet).",
        "A1 — Activate ability of C1 (Sozin's Comet). Native description:"
        " Foretell Sozin's Comet.",
        "A2 — Pass priority.",
    ]
    _foretell(env)
    decision = capture_text_decision(env)
    assert "; zone exile; " in _card_line(decision.text, "C1")
    assert "; foretold, face down" in _card_line(decision.text, "C1")
    assert [a.description for a in decision.actions] == ["Pass priority"]


@pytest.mark.parametrize("with_muldrotha", [False, True])
def test_zul_ashur_graveyard_cast_in_text_and_policy_input(
    with_muldrotha: bool,
) -> None:
    env = priority_root(
        ("Lightning Bolt",),
        ("Mountain", "Swamp", "Swamp", "Hungry Ghoul", "Zul Ashur, Lich Lord")
        + (("Muldrotha, the Gravetide",) if with_muldrotha else ()),
    )
    _choose(env, "Cast ")
    _choose(env, "Hungry Ghoul")
    for _ in range(2):
        _choose(env, "Pass priority")
    _choose(env, "Zul Ashur")
    _choose(env, "Hungry Ghoul")
    for _ in range(2):
        _choose(env, "Pass priority")

    decision = capture_text_decision(env)
    casts = [a for a in decision.actions if a.description.startswith("Cast ")]
    if with_muldrotha:
        assert len(casts) == 2
        [muldrotha] = [a for a in casts if "Creature for this turn" in a.description]
        [cast] = [a for a in casts if "using Zul Ashur" in a.description]
        branch = env.clone_env()
        submit_response(branch, capture_text_decision(branch), muldrotha.reference)
        assert "Creature graveyard play this turn" in capture_text_decision(branch).text
        for viewer in (0, 1):
            board = decision_surface_view(branch, viewer)
            seat = "agent" if viewer == env.current_agent_index() else "opponent"
            [(_, kind)] = board[seat]["spent_graveyard_types"]
            assert kind == "Creature"
    else:
        [cast] = casts
    assert "Hungry Ghoul" in cast.description
    alias = cast.description.split()[1]
    assert "may be cast from graveyard by You: cast for {1}{B}, this turn only" in (
        _card_line(decision.text, alias)
    )
    observation = _viewer_observation(decision)
    space = ObservationSpace(ObservationConfig())
    encoded = observation_arrays(space, observation)
    if with_muldrotha:
        projected = [
            a
            for a in describe_actions(observation)
            if a["type"] == "PRIORITY_CAST_SPELL"
        ]
        assert len(projected) == 2
        for action in projected:
            label = action["description"]
            quota = encoded["actions"][action["index"], column("actions", "quota_type")]
            assert (quota > 0) == ("using Muldrotha" in label)
            assert "using Muldrotha" in label or "using Zul Ashur" in label
    rows = encoded["agent_cards"]
    row = next(
        i for i, card in enumerate(observation.agent_cards) if card.cast_permissions
    )
    assert rows[row, CARD_PERMISSION_INDEX] == 1
    assert rows[row, column("agent_cards", "permission_this_turn")] == 1
    for viewer in (0, 1):
        board = decision_surface_view(env, viewer)
        seat = "agent" if viewer == env.current_agent_index() else "opponent"
        [ghoul] = [c for c in board[seat]["graveyard"] if c["name"] == "Hungry Ghoul"]
        assert ghoul["cast_permission"]["cost"] == "{1}{B}"
        assert ghoul["cast_permission"]["this_turn"]
    # Exercise both wire orders through text and Academy's capture reader.
    for free_first in (False, True):
        payload = json.loads(decision.capture_json)
        state = payload["observation"]["viewer_state"]
        card = next(card for card in state["agent_cards"] if "cast_permission" in card)
        paid = card.pop("cast_permission")
        free = paid | {"cost": {"cost": [0] * 6, "mana_value": 0}}
        card["cast_permissions"] = [free, paid] if free_first else [paid, free]
        line = _card_line(render_decision(_redigest(payload)).text, alias)
        assert "cast for {1}{B}" in line and "cast for {0}" in line
        restored = managym.Observation.from_json(json.dumps(state))
        ghoul = next(
            c
            for c in serialize_observation(restored)["agent"]["graveyard"]
            if c["id"] == card["id"]
        )
        assert {grant["cost"] for grant in ghoul["cast_permissions"]} == {
            "{1}{B}",
            "{0}",
        }
        # A public source sustains one specific cost. Swapping those sources
        # must exchange their terms even when every legal action stays fixed.
        sources = state["agent_permanents"][:2]
        first_permanent = 3 + 2 * space.config.max_cards_per_player
        source_terms = []
        for order in (sources, sources[::-1]):
            for grant, permanent in zip(card["cast_permissions"], order, strict=True):
                grant["source_permanent_id"] = permanent["id"]
            bound = managym.Observation.from_json(json.dumps(state))
            buffers = observation_arrays(space, bound)
            facts = buffers["facts"]
            owners = facts[:, column("facts", "object")]
            source_terms.append(
                [facts[owners == first_permanent + i, 1:] for i in range(2)]
            )

        # Changing only entitlement changes the linked terms for policy and people.
        first = card["cast_permissions"][0]
        first["follows_source_controller"] = True
        following = managym.Observation.from_json(json.dumps(state))
        following_card = next(c for c in following.agent_cards if c.id == card["id"])
        assert following_card.cast_permissions[0].follows_source_controller
        assert not np.array_equal(observation_arrays(space, following)["facts"], facts)
        line = _card_line(render_decision(_redigest(payload)).text, alias)
        assert (
            "permission follows the controller of" in line
            and "while they control" in line
        )
        board_card = next(
            c
            for c in serialize_observation(following)["agent"]["graveyard"]
            if c["id"] == card["id"]
        )
        assert board_card["cast_permissions"][0]["follows_source_controller"]
        del first["follows_source_controller"]

        first["flashback"] = True
        flashed = managym.Observation.from_json(json.dumps(state))
        assert not np.array_equal(observation_arrays(space, flashed)["facts"], facts)
        line = _card_line(render_decision(_redigest(payload)).text, alias)
        assert "with flashback" in line
        board_card = next(
            c
            for c in serialize_observation(flashed)["agent"]["graveyard"]
            if c["id"] == card["id"]
        )
        assert board_card["cast_permissions"][0]["flashback"]
        del first["flashback"]

        # A reader using the original card columns still sees the first grant.
        card["cast_permission"] = card.pop("cast_permissions")[0]
        single = managym.Observation.from_json(json.dumps(state))
        np.testing.assert_array_equal(
            observation_arrays(space, single)["agent_cards"], buffers["agent_cards"]
        )
        original, swapped = source_terms
        assert len(original[0]) and not np.array_equal(original[0], original[1])
        np.testing.assert_array_equal(original[0], swapped[1])
        np.testing.assert_array_equal(original[1], swapped[0])
    submit_response(env, decision, cast.reference)


def test_a_foretold_card_is_cast_from_exile_on_a_later_turn() -> None:
    env = priority_root(("Sozin's Comet",), ("Mountain",) * 6)
    _foretell(env)
    for _ in range(200):
        decision = capture_text_decision(env)
        if (
            "Turn 3. Phase: first main." in decision.text
            and "Active player: You. Acting player: You." in decision.text
        ):
            break
        passing = next(
            (a for a in decision.actions if a.description == "Pass priority"),
            decision.actions[0],
        )
        submit_response(env, decision, passing.reference)
    else:
        raise AssertionError("the owner's next main phase was not reached")
    cast = next(a for a in decision.actions if a.description.startswith("Cast "))
    alias = cast.description.removeprefix("Cast ").split(" ", 1)[0]
    # A lone route still names its permission and price.
    assert cast.description == (
        f"Cast {alias} (Sozin's Comet). Native description: "
        "Cast Sozin's Comet using foretell for {2}{R}"
    )
    line = _card_line(decision.text, alias)
    assert "; zone exile; " in line and "; foretold, face down" in line


def test_an_ally_is_cast_from_the_visible_top_of_the_library() -> None:
    env = priority_root((), ("Hakoda, Selfless Commander",) + ("Plains",) * 4)
    decision = capture_text_decision(env)
    assert decision.actions[0].description == (
        "Cast C1 (Hakoda, Selfless Commander). "
        "Native description: Cast Hakoda, Selfless Commander from library"
    )
    assert "; zone library; " in _card_line(decision.text, "C1")
    submit_response(env, decision, decision.actions[0].reference)
    stack = capture_text_decision(env).text.split(
        "Stack (native order, top to bottom):\n", 1
    )[1]
    assert stack.startswith(
        "S1 (Hakoda, Selfless Commander): spell [D1]; controller You; "
        "source S1 (Hakoda,"
    )


# Every observed field and the LLM text that states it, or why none is needed.
# A field added to the native observation fails here until it is listed.
_TEXT_FIELDS: dict[type, dict[str, str]] = {
    managym.ObservationCharacteristics: {
        "name": "the object's alias and definition line",
        "printed_loyalty": "printed loyalty N",
        "text_box": "Rules:",
        "power": "power/toughness",
        "toughness": "power/toughness",
        "mana_cost": "cost on the bound definition or on the occurrence",
        "card_types": "type flags",
        "keywords": "effective keywords or spell/card keywords",
        "is_legendary": "legendary",
        "is_ally": "Ally",
        "is_lesson": "Lesson",
        "ward_cost": "ward mana value",
        "ward_life": "ward: pay N life",
        "ward_program": "ward: pay N life (the same price in learning tokens)",
        "kicker_cost": "kicker mana value or the definition's kicker rule",
    },
    managym.Permanent: {
        "mana_value": "the battlefield form’s mana value",
        "attacked_permanent": "attacking <defender alias>",
        "loyalty_activated_this_turn": "activated a loyalty ability this turn",
        "counters_put_this_turn": "counter_put_this_turn",
        "characteristics": "effective name, P/T, types, keywords, cost, ward and Rules",
        "object_id": "the permanent's exact object alias",
        "owner_id": "owner",
        "is_token": "token",
        "id": "the permanent's alias",
        "registry_key": "[definition]",
        "controller_id": "controller",
        "hexproof_from": "hexproof from the observed source quality",
        "protection_from": "protection from the observed source quality",
        "entry_controller_id": "entered under the entry controller's control",
        "tapped": "tapped",
        "damage": "damage",
        "is_summoning_sick": "summoning sick",
        "attacked_this_turn": "attacked this turn",
        "kicked": "kicked",
        "cast_with": "cast with <keyword>",
        "entered_this_turn": "entered this turn",
        "plus1_counters": "+1/+1 counters",
        "cant_be_blocked_this_turn": "cannot be blocked this turn",
        "is_animated": "animated",
        "has_exile_link": "holds exile link",
        "exile_if_dies_this_turn": "exile if dies this turn",
        "chosen": "chosen color, creature type or card name",
        "temp_subtypes": "temporary subtypes",
        "counters": "<kind> counters",
        "effects": "effect",
        "copy": "copy of D<n>, except ...",
        "timestamp": "effects are listed in timestamp order; a permanent's "
        "static abilities apply in its battlefield order",
        "attached_to": "attached to",
        "name": "name set to",
        "creature_types": "creature types set to",
        "is_granted_land": "land through an effect",
        "attacking": "attacking",
        "blocked": "blocked",
        "first_strike_participant": "participated in the first-strike damage step",
        "exhausted_abilities": "exhaust abilities used",
        "power_up_activations": "power-up abilities activated",
        "phased_out": "phased out",
        "designations": "harnessed, suspected, prepared",
        "class_level": "class level",
        "chosen_modes": "modes already chosen",
        "once_each_turn_used": "once-each-turn abilities used this turn",
        "granted_firebending": "firebending",
        "blocking": "blocking",
        "abilities_lost": "has lost all abilities, or has lost base abilities",
        "remaining_activated_abilities": "remaining activated ability",
        "face_down": "face down",
        "back_face_up": "double-faced with front or back face up",
        "ability_resolutions": "ability N resolved",
        "activation_resolutions": "activated ability N resolved",
        "combat_damage_to_players": "seats dealt combat damage by the source this turn",
        "damaged_permanents": "dealt damage to each named permanent this turn",
        "crewed_vehicles": "crewed each named Vehicle this turn",
        "chosen_permanents": "chose each named permanent",
        "used_abilities": "used-up abilities",
        "dealt_damage_this_turn": "dealt damage this turn",
        "dealt_combat_damage": "has dealt combat damage since entering",
        "transforms": "transformed N times",
        "colors": "colors",
        "keyword_counter_timestamps": "keyword counter timestamps",
    },
    managym.CastPermission: {
        "player_id": "permitted player alias",
        "cost": "cast for <mana>",
        "this_turn": "this turn only",
        "through_next_turn": "until the end of their next turn",
        "one_of": "only one of its group",
        "own_turn_only": "during their own turn only",
        "after_turn": "only after turn N",
        "source_permanent_id": "while they control / permission follows controller of <source>",
        "flash": "as though it had flash",
        "any_mana": "spending mana of any type",
        "waterbend": "generic may be paid by waterbending",
        "foretold": "foretold, face down",
        "follows_source_controller": "permission follows the controller of <source>",
        "flashback": "with flashback, exiling the spell when it leaves the stack",
        "harmonize": "with harmonize, optionally tapping a creature to reduce it, "
        "exiling the spell when it leaves the stack",
        "on_adventure": "permanent spell only",
        "prepared": "prepared copy, kept while linked to its source",
        "face_down": "face down in exile",
        "play_lands": "as a land play",
        "pay_life": "paying life equal to mana value instead of the mana cost",
        "put_lore_counter_on_source": "they put a lore counter on its source this turn",
        "until_your_next_end_step": "until their next end step",
        "condition": "if <condition>",
        "cost_increase": "which costs <mana> more to cast",
        "lands_enter_tapped": "a land played this way enters tapped",
        "warped": "warped",
    },
    managym.Card: {
        "colors": "colors",
        "characteristics": "name, P/T, types, keywords, cost, ward, kicker and Rules",
        "id": "the card's alias",
        "registry_key": "[definition]",
        "owner_id": "owner",
        "zone": "zone",
        "is_token": "token",
        "face_down": "face down",
        "cast_permissions": "all visible play permissions",
        "x": "announced X",
        "from_battlefield_this_turn": "put into the graveyard from the battlefield this turn",
        "put_into_graveyard_this_turn": "put into the graveyard this turn",
        "discarded_this_turn": "discarded this turn",
        "drawn_this_turn": "drawn this turn",
        "counters": "stash counters",
        "chosen_creature_type": "chosen creature type",
    },
    managym.StackObject: {
        "colors": "colors",
        "cast_from_graveyard": "cast from graveyard",
        "cast_with": "cast with <keyword>",
        "combat_damage_to_players": "seats dealt combat damage by the source this turn",
        "mana_spent": "mana spent to cast",
        "source_power": "source power in the ability description",
        "paid_amount": "paid-cost amount in the ability description",
        "ability_resolutions": "prior resolutions this turn",
        "characteristics": "spell characteristics; absent for abilities",
        "object_id": "the spell's exact object alias",
        "owner_id": "Spell: owner",
        "is_copy": "copy",
        "effective_mana_value": "mana value including announced X",
        "announced_x": "X = (zero when the announced value is zero)",
        "stack_object_id": "S<n>",
        "kind": "spell/activated ability/triggered ability",
        "controller_id": "controller",
        "source_card_registry_key": "[definition]",
        "source_permanent_id": "source",
        "description": "the ability text",
        "chosen_mode": "mode",
        "ability_index": "ability",
        "targets": "targets",
        "x": "X =",
        "granted_keywords": "granted keywords",
        "kicked": "kicked",
        "sneak_defender": "enters attacking",
        "from_prepared": "prepare spell",
        "flashback": "cast with flashback",
        "chosen_creature_type": "chosen <creature type>",
    },
    managym.PlayerTurnHistory: {
        "attacked": "This turn: attacked",
        "permanents_sacrificed": "sacrificed",
        "land_entered": "had a land enter",
        "cards_drawn": "drew",
        "cards_discarded": "discarded N cards",
        "cards_from_library_to_graveyard": "put N cards into their graveyard from their library",
        "scried": "scried",
        "surveilled": "surveilled",
        "proliferated": "proliferated",
        "flipped_coin": "flipped a coin",
        "plays_outside_hand": "from outside their hand",
        "cards_left_graveyard": "had N cards leave their graveyard",
        "cards_put_into_exile": "had N cards put into exile",
        "tokens_created": "created N tokens",
        "dilemmas_faced": "faced N dilemmas",
        "permanents_returned_to_hand": "had N permanents returned to their hand",
        "plus_one_counters_put_on_creatures": "put N +1/+1 counters on creatures",
        "counters_put_on_creatures": "put N counters on creatures",
        "searched_library": "searched their library",
        "noncombat_damage_taken": "took N noncombat damage",
        "combat_damage_taken": "took N combat damage",
        "bent": "bent",
        "life_gained": "gained N life",
        "creatures_died": "they controlled die",
        "permanents_left": "leave the battlefield",
        "nonland_permanents_left": "nonland)",
        "warped_this_turn": "cast a spell for warp",
        "loyalty_abilities_activated": "activated N loyalty abilities",
        "exhaust_abilities_activated": "began N exhaust activations",
        "speed_trigger_fired": "already had their speed trigger fire",
        "equip_abilities_activated": "activated N equip abilities",
        "max_attack_batch_power": "attacked with up to N total power at once",
        "combat_phases": "began N combat phases",
        "end_steps": "began N end steps",
        "mana_spent_casting": "spent N mana casting spells",
        "life_gains": "gained life N times",
        "life_lost": "lost N life",
    },
    managym.Player: {
        "id": "the player's alias",
        "player_index": "seat label",
        "is_agent": "the viewer's own section",
        "is_active": "active player",
        "life": "life",
        "counters": "public counter kinds and counts",
        "zone_counts": "zone counts",
        "graveyard_lessons": "graveyard Lessons",
        "combat_mana": "combat mana",
        "mana": "mana pool",
        "lesson_mana": "Restricted mana",
        "known_hand": "known hand",
        "known_library": "Known library position N from top",
        "main_counts": "Main deck, or Decklist: closed",
        "unseen_counts": "Unseen cards",
        "sideboard_counts": "Initial sideboard",
        "remaining_sideboard_counts": "Remaining sideboard",
        "keeps_red_mana": "Keeps unspent red mana",
        "hexproof": "Has hexproof",
        "no_maximum_hand_size": "Has no maximum hand size",
        "enduring_story": "Has an enduring story",
        "speed": "Has speed N",
        "turn_history": "This turn:",
        "noncombat_damage_taken_last_turn": "Took N noncombat damage last turn.",
        "spells_cast": "cast N spells",
        "spells_cast_last_turn": "Last turn: cast N spells",
        "extra_turns": "extra turn",
        "extra_turns_begun": "Has begun N extra turn(s)",
        "cast_in_earlier_turn": "Has cast a spell in an earlier turn",
        "additional_combats": "additional combat phase",
        "additional_upkeep_steps": "additional upkeep step",
        "additional_end_steps": "additional end step",
        "restricted_mana": "Restricted mana for",
        "pooled_mana_classes": "Of the mana above",
        "spent_graveyard_types": "graveyard play this turn",
        "combat_damage_sources": "Dealt combat damage this turn by",
        "hand_only_until": "Can cast spells only from hand",
        "effects": "Effect:",
    },
    managym.PooledManaClass: {
        "effect": "puts",
        "mana": "amounts by color",
        "restriction": "only for",
        "combat": "expires at end of combat or at step end",
        "expiry": "expires at end of",
        "program": "the same class stated by rider, restriction and expiry",
    },
    managym.RestrictedMana: {
        "spells": "only for <subtypes> spells",
        "abilities": "abilities of <subtypes> sources",
        "except_nonartifact_spells": "for anything but nonartifact spells",
        "mana": "amounts by color",
    },
    managym.SideboardCard: {
        "candidate_id": "the outside-game candidate alias O<n>",
        "owner_id": "owner",
        "registry_key": "[definition]",
        "name": "name in O<n> (<name>)",
        "text_box": "Rules",
    },
    managym.ContinuousEffect: {
        "description": "the effect phrase of a rules payload",
        "program": "the same payload's tokens, stated by its description",
        "modification": "the effect phrase",
        "power": "+P/+T or base power/toughness",
        "toughness": "+P/+T or base power/toughness",
        "amount": "firebending N",
        "keywords": "the keywords gained",
        "subtypes": "is also",
        "color": "keeps unspent <color> mana",
        "duration": "until end of turn:",
        "source_registry_key": "(from D<n>)",
        "source_name": "the definition line of (from D<n>)",
        "timestamp": "listed in timestamp order",
    },
    managym.SharedEffect: {
        "effect": "one complete effect phrase and timestamp rank",
        "controller_id": "controller alias",
        "source": "exact source alias with capture incarnation admission",
        "members": "affects each named member, including duplicates",
    },
    managym.EffectObject: {
        "object_id": "public player/permanent alias",
        "incarnation": "checked against the captured current object",
    },
    managym.EffectMembership: {
        "target": "affected public object alias",
        "order": "record ordinal for exact reconstruction",
    },
    managym.CopyEffect: {
        "registry_key": "copy of D<n>",
        "name": "the definition line of D<n>",
        "exceptions": "except <effect phrase>",
    },
    managym.Turn: {
        "creature_died_this_turn": "A creature died this turn.",
        "day_night": "It is day. / It is night.",
        "turn_number": "Turn",
        "phase": "Phase",
        "step": "Step",
        "active_player_id": "active player",
        "agent_player_id": "the viewer's own section",
        "last_turn_player_id": "Previous turn's active player",
    },
}


_OBSERVATION_TYPE_EXCLUSIONS: dict[type, str] = {
    managym.Action: "rendered in the decision offers list rather than board state",
    managym.ActionSpace: "rendered as the decision prompt and offers list",
    managym.CardTypes: "type flags summarized inside ObservationCharacteristics",
    managym.ClauseTarget: "rendered as continuation frame target clauses",
    managym.ContinuationFrame: "rendered through continuation obligations and stages",
    managym.EventData: "recent history events rendered as log lines",
    managym.Keywords: "keyword flags summarized inside ObservationCharacteristics",
    managym.ManaCost: "formatted as mana symbols inside card and permission lines",
    managym.ManaOutput: "rendered inside continuation mana choices",
    managym.Observation: "top-level container whose sections are checked via its child types",
    managym.StackTarget: "superseded in LLM text by exact ContinuationFrame.targets clauses",
    managym.UnfundedMana: "the active payment balance is rendered from DecisionContext.mana_progress",
    managym.VisibleReference: "rendered as object/player aliases inside continuation clauses",
}


def test_every_observed_field_type_is_listed() -> None:
    stub = Path(__file__).resolve().parents[2] / "managym" / "__init__.pyi"
    tree = ast.parse(stub.read_text(encoding="utf-8"))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}

    def referenced(name: str) -> set[str]:
        node = classes.get(name)
        if node is None:
            return set()
        out: set[str] = set()
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                for child in ast.walk(stmt.annotation):
                    if isinstance(child, ast.Name) and child.id in classes:
                        out.add(child.id)
        return out

    reachable: set[str] = set()
    queue = ["Observation"]
    while queue:
        current = queue.pop(0)
        if current in reachable:
            continue
        reachable.add(current)
        queue.extend(sorted(referenced(current) - reachable))

    observed_types = {
        getattr(managym, name)
        for name in reachable
        if any(
            isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            for stmt in classes[name].body
        )
    }
    assert set(_TEXT_FIELDS).isdisjoint(_OBSERVATION_TYPE_EXCLUSIONS)
    assert observed_types == set(_TEXT_FIELDS) | set(_OBSERVATION_TYPE_EXCLUSIONS)


@pytest.mark.parametrize("kind", list(_TEXT_FIELDS), ids=lambda kind: kind.__name__)
def test_every_observed_field_has_llm_text(kind: type) -> None:
    observed = {name for name in dir(kind) if not name.startswith("_")}
    assert observed == set(_TEXT_FIELDS[kind])


@pytest.mark.parametrize("creature", ["Drogskol Reaver", "Gray Ogre"])
def test_combat_damage_windows_in_text_and_academy(creature: str) -> None:
    env = priority_root((), (creature,))
    windows: list[str] = []
    for _ in range(32):
        decision = capture_text_decision(env)
        frame = decision_surface_view(env, 0)
        turn = frame["turn"]
        if turn["step"] == "COMBAT_END":
            break
        if turn["step"] in ("COMBAT_FIRST_STRIKE_DAMAGE", "COMBAT_DAMAGE"):
            expected_label = (
                "Step: first-strike combat damage."
                if turn["step"] == "COMBAT_FIRST_STRIKE_DAMAGE"
                else "Step: combat damage."
            )
            assert expected_label in decision.text
            participant = frame["agent"]["battlefield"][0].get(
                "first_strike_participant", False
            )
            assert participant == (creature == "Drogskol Reaver")
            assert (
                "participated in the first-strike damage step" in decision.text
            ) == participant
            if not windows or windows[-1] != turn["step"]:
                windows.append(turn["step"])
        action = next(
            a
            for a in decision.actions
            if a.description.startswith("Attack with ")
            or a.description == "Pass priority"
        )
        submit_response(env, decision, action.reference)
    else:
        raise AssertionError("end of combat was not reached")
    assert windows == (
        ["COMBAT_FIRST_STRIKE_DAMAGE", "COMBAT_DAMAGE"]
        if creature == "Drogskol Reaver"
        else ["COMBAT_DAMAGE"]
    )


def test_combat_lost_abilities_used_activations_and_player_state_text() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    state["turn"]["creature_died_this_turn"] = True
    state["turn"]["day_night"] = "night"
    mountain, ogre = state["agent_permanents"]
    ogre |= {
        "attacking": True,
        "abilities_lost": True,
        "ability_resolutions": [[1, 2]],
        "activation_resolutions": [[0, 3]],
        "used_abilities": [0],
        "dealt_damage_this_turn": True,
    }
    mountain |= {
        "blocking": ogre["id"],
        "damaged_permanents": [ogre["id"]],
        "combat_damage_to_players": [1],
    }
    state["agent"] |= {
        "keeps_red_mana": True,
        "no_maximum_hand_size": True,
        "extra_turns": 1,
        "extra_turns_begun": 2,
        "cast_in_earlier_turn": True,
        "spells_cast": 2,
        "turn_history": {
            "attacked": True,
            "permanents_sacrificed": 2,
            "land_entered": True,
            "cards_drawn": 1,
            "life_gains": 2,
            "life_gained": 5,
            "creatures_died": 1,
            "life_lost": 3,
        },
        "restricted_mana": [
            {"except_nonartifact_spells": True, "mana": [0, 0, 0, 0, 0, 2]}
        ],
    }
    decision = render_decision(_redigest(payload))
    observation = _viewer_observation(decision)
    battlefield = serialize_observation(observation)["agent"]["battlefield"]
    assert battlefield[0]["combat_damage_to_players"] == [1]
    assert "dealt combat damage to seat 1 this turn" in decision.text
    assert battlefield[0]["damaged_permanents"] == [ogre["id"]]
    facts = observation_arrays(ObservationSpace(ObservationConfig()), observation)[
        "facts"
    ]
    assert "A creature died this turn." in decision.text
    assert serialize_observation(observation)["turn"]["creature_died_this_turn"]
    assert "It is night." in decision.text
    assert serialize_observation(observation)["turn"]["day_night"] == "night"
    turn = observation.turn
    with pytest.raises(ValueError, match="day_night"):
        turn.day_night = "dusk"
    turn.day_night = None
    assert turn.day_night is None
    turn_state = observation_arrays(ObservationSpace(), observation)[
        "player_turn_state"
    ]
    assert turn_state[0, column("player_turn_state", "creatures_died")] == 1
    counts = facts[facts[:, FACT_KIND_INDEX] == FACT_ABILITY_RESOLUTION]
    assert counts[:, [FACT_ID_INDEX + 1, FACT_VALUE_INDEX]].tolist() == [[1, 2]]
    assert turn_state[0, column("player_turn_state", "life_gains")] == 2
    assert turn_state[0, column("player_turn_state", "life_gained")] == 5
    assert "gained 5 life" in decision.text
    text = decision.text
    assert "; blocking P2 (Gray Ogre);" in text
    assert "dealt damage to P2 (Gray Ogre) this turn" in text
    assert "; attacking;" in text
    assert (
        "; has lost all abilities; ability 2 resolved 2 times this turn; activated ability 1 resolved 3 times this turn; used-up abilities 1; dealt damage this turn"
        in text
    )
    assert "Keeps unspent red mana until end of turn." in text
    assert "Has no maximum hand size for the rest of the game." in text
    assert "Will take 1 extra turn(s) after this one." in text
    assert "Has begun 2 extra turn(s) this game." in text
    assert "Has cast a spell in an earlier turn of this game." in text
    assert (
        "This turn: attacked; sacrificed 2 permanents; had a land enter under "
        "their control; drew 1 card; gained life 2 times; gained 5 life; had 1 "
        "creature they controlled die; lost 3 life; cast 2 spells." in text
    )
    assert "Restricted mana for anything but nonartifact spells: C 2." in text


def test_turn_and_lifetime_history_reaches_text_and_native_rows() -> None:
    env = priority_root((), ("Gray Ogre",))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    state["agent_permanents"][0]["dealt_combat_damage"] = True
    state["agent"]["turn_history"] = {
        "cards_from_library_to_graveyard": 2,
        "scried": True,
        "surveilled": True,
        "searched_library": True,
        "noncombat_damage_taken": 3,
        "combat_damage_taken": 2,
    }
    state["agent"]["noncombat_damage_taken_last_turn"] = 4

    decision = render_decision(_redigest(payload))
    assert "has dealt combat damage since entering" in decision.text
    assert "Took 4 noncombat damage last turn." in decision.text
    assert (
        "This turn: put 2 cards into their graveyard from their library; "
        "scried; surveilled; searched their library; took 3 noncombat damage; "
        "took 2 combat damage." in decision.text
    )
    observation = _viewer_observation(decision)
    arrays = observation_arrays(ObservationSpace(), observation)
    turn = arrays["player_turn_state"][0]
    assert turn[column("player_turn_state", "noncombat_damage_taken_last_turn")] == 4
    assert turn[column("player_turn_state", "cards_from_library_to_graveyard")] == 2
    assert turn[column("player_turn_state", "combat_damage_taken")] == 2
    combat_damage = column("agent_permanents", "dealt_combat_damage")
    assert arrays["agent_permanents"][0, combat_damage] == 1


def test_pooled_mana_text_puts_amounts_before_optional_qualifiers() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    payload["observation"]["viewer_state"]["agent"]["pooled_mana_classes"] = [
        {"mana": [0, 0, 0, 2, 0, 0], "combat": True, "program": []},
        {
            "mana": [0, 0, 0, 3, 3, 0],
            "combat": False,
            "expiry": "end_of_turn",
            "program": [],
        },
        {
            "mana": [0, 0, 0, 0, 1, 0],
            "restriction": "creature spells",
            "effect": "a +1/+1 counter on a non-Human creature spell it casts",
            "combat": False,
            "program": [],
        },
        {
            "mana": [0, 0, 0, 0, 0, 1],
            "restriction": "anything but spells from hand",
            "combat": False,
            "program": [],
        },
    ]
    text = render_decision(_redigest(payload)).text
    assert "Of the mana above: R 2; expires at end of combat." in text
    assert "Of the mana above: R 3, G 3; expires at end of turn." in text
    assert (
        "Of the mana above: C 1; for anything but spells from hand; expires at step end."
        in text
    )
    assert (
        "Of the mana above: G 1; only for creature spells; puts a +1/+1 counter on a "
        "non-Human creature spell it casts; expires at step end."
    ) in text
    assert "Combat mana:" not in text


def test_counters_on_a_card_off_the_battlefield_reach_text() -> None:
    env = priority_root(("Gray Ogre",), ())
    payload = json.loads(capture_text_decision(env).capture_json)
    cards = payload["observation"]["viewer_state"]["agent_cards"]
    cards[0]["counters"] = {"stash": 1}
    text = render_decision(_redigest(payload)).text
    assert "; stash counters 1;" in text


def test_player_poison_count_reaches_text_and_academy() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    state["opponent"]["counters"] = {"poison": 8}
    assert "counters 8 poison" in render_decision(_redigest(payload)).text
    observation = managym.Observation.from_json(json.dumps(state))
    projected = serialize_observation(observation)
    assert projected["opponent"]["counters"] == {"poison": 8}
    assert "counters" not in projected["agent"]


def test_layered_colors_keyword_counters_and_rules_payload_text() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    mountain, ogre = state["agent_permanents"]
    ogre |= {
        "colors": ["Blue", "Black"],
        "keyword_counter_timestamps": {"flying": 77},
    }
    mountain["colors"] = []
    ogre["effects"] = [
        {
            "program": [[3, 1]],
            "description": "It is blue and black.",
            "modification": "SetColors",
            "duration": "Indefinite",
            "timestamp": 90,
        }
    ]
    state.pop("shared_effects")
    text = render_decision(_redigest(payload)).text
    assert "; colors Blue, Black;" in text
    assert "; colors colorless" in text
    assert "keyword counter timestamps {'flying': 77}" in text
    assert "It is blue and black." in text


def test_protection_and_hexproof_reach_both_viewer_presentations() -> None:
    env = priority_root(
        ("Lightning Bolt",),
        ("Mountain", "Knight of Grace", "Progenitus", "Crystal Barricade"),
        opponent=("Crystal Barricade",),
    )
    decision = capture_text_decision(env)
    assert "hexproof from black" in decision.text
    assert "protection from everything" in decision.text
    assert "Has hexproof." in decision.text
    board = serialize_observation(_viewer_observation(decision))["agent"]
    assert board["hexproof"]
    assert any(p.get("hexproof_from") == ["black"] for p in board["battlefield"])
    assert any(p.get("protection_from") == ["everything"] for p in board["battlefield"])
    _choose(env, "Cast ")
    choices = [action.description for action in capture_text_decision(env).actions]
    assert "Target You" in choices
    assert len(choices) == 4
    assert any("Knight of Grace" in choice for choice in choices)
    assert sum("Crystal Barricade" in choice for choice in choices) == 2
    assert all("Progenitus" not in choice for choice in choices)


def test_stripped_permanents_keep_their_remaining_activated_ability() -> None:
    env = priority_root(
        (),
        ("Magus of the Moon", "Dark Depths", "Forest"),
        opponent=("Echoing Deeps",),
    )
    surface = decision_surface_view(env, 0)
    board = surface["agent"]["battlefield"] + surface["opponent"]["battlefield"]
    permanents = {permanent["name"]: permanent for permanent in board}
    survivor = {"label": "{T}: Add {R}", "granted": True, "source": "Magus of the Moon"}
    assert "remaining_activated_abilities" not in permanents["Forest"]

    lines = capture_text_decision(env).text.splitlines()
    for name in ("Dark Depths", "Echoing Deeps"):
        assert permanents[name]["remaining_activated_abilities"] == [survivor]
        [line] = [x for x in lines if f"({name})" in x and "owner " in x]
        assert (
            "has lost base abilities; remaining activated ability {T}: Add {R}" in line
        )
        assert "has lost all abilities" not in line


def test_changeling_reaches_the_elf_anthem_and_viewer_text() -> None:
    env = priority_root((), ("Taurean Mauler", "Dwynen, Gilt-Leaf Daen"))
    decision = capture_text_decision(env)
    assert "effective keywords changeling" in decision.text
    board = serialize_observation(_viewer_observation(decision))["agent"]["battlefield"]
    mauler = next(
        permanent for permanent in board if permanent["name"] == "Taurean Mauler"
    )
    assert mauler["keywords"] == ["changeling"]
    assert (mauler["power"], mauler["toughness"]) == (3, 3)


def test_shroud_reaches_viewer_text_and_observation() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    _, ogre = state["agent_permanents"]
    ogre["keywords"]["shroud"] = True
    if "card" in ogre and ogre["card"] is not None:
        ogre["card"]["keywords"]["shroud"] = True
    else:
        for card in state["agent_cards"]:
            if card["name"] == "Gray Ogre":
                card["keywords"]["shroud"] = True
    effect = {
        "modification": "AddKeywords",
        "keywords": ["shroud"],
        "duration": "EndOfTurn",
        "timestamp": 90,
    }
    ogre["effects"] = [effect]
    incarnation = next(
        link["incarnation"]
        for link in payload["objects"].values()
        if link.get("permanent_id") == ogre["id"]
    )
    state["shared_effects"] = [
        {
            "effect": effect,
            "controller_id": state["agent"]["id"],
            "source": None,
            "members": [
                {
                    "target": {"object_id": ogre["id"], "incarnation": incarnation},
                    "order": 0,
                }
            ],
        }
    ]
    decision = render_decision(_redigest(payload))
    ogre_line = next(
        line
        for line in decision.text.splitlines()
        if "Gray Ogre" in line and "effective keywords" in line
    )
    assert "; effective keywords shroud;" in ogre_line
    effect_line = next(
        line for line in decision.text.splitlines() if line.startswith("Effect 1: ")
    )
    assert "shroud" in effect_line and "until end of turn" in effect_line
    viewer_obs = _viewer_observation(decision)
    assert viewer_obs.agent_permanents[1].characteristics.keywords.shroud
    board = serialize_observation(viewer_obs)["agent"]["battlefield"]
    projected = next(
        permanent for permanent in board if permanent["name"] == "Gray Ogre"
    )
    assert projected["keywords"] == ["shroud"]


def test_permanent_control_and_blocked_status_are_visible() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"), opponent=("Gray Ogre",))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    agent_id = state["agent"]["id"]
    opponent_id = state["opponent"]["id"]
    _, my_ogre = state["agent_permanents"]
    my_ogre.update(entry_controller_id=opponent_id, attacking=True, blocked=True)
    opp_ogre = state["opponent_permanents"][0]
    opp_ogre.update(entry_controller_id=agent_id)
    lines = render_decision(_redigest(payload)).text.splitlines()
    my_line = next(line for line in lines if "entered under Opponent's control" in line)
    assert "; blocked;" in my_line and "; attacking;" in my_line
    assert any("entered under your control" in line for line in lines)


def test_armor_wars_spell_cost_reaches_text_observation() -> None:
    env = priority_root(("Armor Wars",), ("Island", "Mountain", "Island", "Mountain"))
    caster = env.current_agent_index()
    env.scenario_clear_hand(1 - caster)
    env.scenario_refresh()
    _choose(env, "(Armor Wars)")
    for _ in range(72):
        obs = env.decision_observation()
        player = obs.agent if obs.agent.player_index == caster else obs.opponent
        grants = [
            effect for effect in player.effects if effect.modification == "SpellCost"
        ]
        if grants:
            break
        index = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if action.action_type
            in (
                managym.ActionEnum.PRIORITY_PASS_PRIORITY,
                managym.ActionEnum.PAY_COST,
                managym.ActionEnum.TAP_FOR_COST,
            )
            or (
                action.action_type == managym.ActionEnum.CHOOSE_MODE
                and action.mode_index == 1
            )
        )
        env.step(index)
    else:
        pytest.fail("Armor Wars chapter II did not resolve")

    [grant] = grants
    assert grant.source_name == "Armor Wars"
    assert grant.program
    phrase = "artifact spells you cast cost {1} less"
    assert effect_phrase(grant) == phrase
    assert f"until end of turn: {phrase} (from D" in capture_text_decision(env).text


@pytest.mark.parametrize("historical", (False, True))
def test_continuous_effect_records_are_stated_in_order_with_duration(
    historical: bool,
) -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    _, ogre = state["agent_permanents"]
    ogre["effects"] = [
        {"modification": "LoseAllAbilities", "duration": "EndOfTurn", "timestamp": 90},
        {
            "modification": "ModifyPt",
            "power": 2,
            "toughness": 0,
            "duration": "EndOfTurn",
            "timestamp": 91,
        },
        {
            "modification": "AddKeywords",
            "keywords": ["flying", "first_strike"],
            "duration": "EndOfTurn",
            "timestamp": 92,
        },
        {
            "modification": "BecomeCreature",
            "duration": "Indefinite",
            "timestamp": 93,
        },
        {
            "modification": "MinBlockers",
            "amount": 4,
            "duration": "EndOfTurn",
            "timestamp": 94,
        },
        {
            "modification": "ClassLevel",
            "amount": 2,
            "duration": "Indefinite",
            "timestamp": 96,
        },
    ]
    state["agent"]["effects"] = [
        {
            "modification": "KeepUnspentMana",
            "color": "Red",
            "duration": "EndOfTurn",
            "timestamp": 95,
        }
    ]
    if historical:
        state.pop("shared_effects")
    else:
        incarnation = next(
            link["incarnation"]
            for link in payload["objects"].values()
            if link.get("permanent_id") == ogre["id"]
        )
        state["shared_effects"] = [
            {
                "effect": effect,
                "controller_id": state["agent"]["id"],
                "source": None,
                "members": [
                    {
                        "target": {"object_id": ogre["id"], "incarnation": incarnation},
                        "order": order,
                    }
                ],
            }
            for order, effect in enumerate(ogre["effects"])
        ]
        state["shared_effects"].append(
            {
                "effect": state["agent"]["effects"][0],
                "controller_id": state["agent"]["id"],
                "source": None,
                "members": [
                    {
                        "target": {
                            "object_id": state["agent"]["id"],
                            "incarnation": None,
                        },
                        "order": len(ogre["effects"]),
                    }
                ],
            }
        )
    text = render_decision(_redigest(payload)).text
    if not historical:
        phrases = [
            "loses all abilities",
            "+2/+0",
            "flying, first strike",
            "is also a creature",
            "can't be blocked except by 4 or more creatures",
            "level 2",
            "keeps unspent red mana",
        ]
        positions = [
            text.index(f"Effect {index}: ") for index in range(1, len(phrases) + 1)
        ]
        assert positions == sorted(positions)
        for position, phrase in zip(positions, phrases, strict=True):
            assert phrase in text[position:].splitlines()[0]
        assert "timestamp rank" in text and "controller You" in text
        return
    assert (
        "; effect until end of turn: loses all abilities"
        "; effect until end of turn: +2/+0"
        "; effect until end of turn: flying, first strike"
        "; effect is also a creature"
        "; effect until end of turn: can't be blocked except by 4 or more creatures"
        "; effect level 2;" in text
    )
    assert "Effect: until end of turn: keeps unspent red mana." in text
    for absent in (
        "attacking",
        "blocking",
        "lost all",
        "used-up",
        "Keeps",
        "hand size",
        "This turn:",
        "dealt damage",
    ):
        assert absent not in decision.text


def test_protection_doubled_damage_and_land_type_loss_records_reach_llm_text() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    mountain, ogre = state["agent_permanents"]
    state.pop("shared_effects")
    state["agent"]["effects"] = [
        {
            "modification": "ProtectionFromOpponents",
            "duration": "Indefinite",
            "timestamp": 90,
        }
    ]
    ogre["effects"] = [
        {
            "modification": "DoubleDamageReceived",
            "duration": "EndOfTurn",
            "timestamp": 91,
        }
    ]
    mountain["effects"] = [
        {
            "modification": "LoseLandTypes",
            "duration": "WhileAffectedHasCounter(Blight)",
            "timestamp": 92,
        }
    ]
    text = render_decision(_redigest(payload)).text
    assert "protection from opponents" in text
    assert "until end of turn: damage it would be dealt is doubled" in text
    assert "while it has the counter: loses all land types" in text


@pytest.mark.parametrize("frequency", [None, 1, 2])
@pytest.mark.parametrize("this_turn", [False, True])
def test_waiting_delayed_trigger_relation_names_its_event_and_duration(
    frequency: int | None, this_turn: bool
) -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    mountain, ogre = payload["observation"]["viewer_state"]["agent_permanents"]
    viewer = payload["observation"]["viewer_state"]["agent"]["player_index"]
    payload["frames"].append(
        {
            "kind": 10,
            "decision": 1,
            "parent": None,
            "controller": viewer,
            "source": {
                "object": None,
                "definition": ogre["registry_key"],
                "player": None,
            },
            "mode": None,
            "ability": None,
            "kicked": False,
            "active_clause": None,
            "targets": [],
            "context": {
                "object": ogre["id"],
                "definition": ogre["registry_key"],
                "player": None,
            },
            "sacrifice": None,
            "cost": None,
            "hybrid": [],
            "lesson": False,
            "waterbend": False,
            "can_decline": False,
            "mana_outputs": [],
            "resolutions_this_turn": 0,
            "this_turn": this_turn,
            "delayed_frequency": frequency,
            "remembered": [
                {
                    "object": mountain["id"],
                    "definition": mountain["registry_key"],
                    "player": None,
                }
            ],
        }
    )
    if frequency is None:
        del payload["frames"][-1]["delayed_frequency"]
    if not this_turn:
        del payload["frames"][-1]["this_turn"]
    text = render_decision(_redigest(payload)).text
    relation = next(
        line for line in text.splitlines() if "waiting delayed trigger" in line
    )
    assert "waits for the watched object to die" in relation
    assert "watching P" in relation and "(Gray Ogre)" in relation
    assert "remembered P" in relation and "(Mountain)" in relation
    assert (
        "waiting ends at this turn's cleanup" if this_turn else "no stated expiry"
    ) in relation
    if frequency is None:
        assert "fires once" not in relation and "fires on each" not in relation
    else:
        assert (
            "fires once" if frequency == 1 else "fires on each matching event"
        ) in relation


def test_a_wait_for_your_next_turn_survives_a_saved_decision() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    frame = {
        "kind": 10,
        "decision": 10,
        "parent": None,
        "controller": payload["observation"]["viewer_state"]["agent"]["player_index"],
        "source": {"object": None, "definition": None, "player": None},
        "mode": None,
        "ability": None,
        "kicked": False,
        "active_clause": None,
        "targets": [],
        "context": None,
        "sacrifice": None,
        "cost": None,
        "hybrid": [],
        "lesson": False,
        "waterbend": False,
        "can_decline": False,
        "mana_outputs": [],
        "resolutions_this_turn": 0,
    }
    payload["frames"].append(frame)
    managym.parse_continuation_frames_json(json.dumps(payload["frames"]))
    assert "on their next turn" in render_decision(_redigest(payload)).text
    frame["decision"] = 11
    with pytest.raises(ValueError, match="invalid continuation frame relationship"):
        managym.parse_continuation_frames_json(json.dumps(payload["frames"]))


@pytest.mark.parametrize("frequency,kind", [(0, 10), (3, 10), (1, 3)])
def test_delayed_frequency_rejects_invalid_capture_codes(
    frequency: int, kind: int
) -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    frame = {
        "kind": kind,
        "decision": 1 if kind == 10 else 0,
        "parent": None,
        "controller": 0,
        "source": {"object": None, "definition": None, "player": None},
        "mode": None,
        "ability": None,
        "kicked": False,
        "active_clause": None,
        "targets": [],
        "context": None,
        "sacrifice": None,
        "cost": None,
        "hybrid": [],
        "lesson": False,
        "waterbend": False,
        "can_decline": False,
        "mana_outputs": [],
        "resolutions_this_turn": 0,
        "delayed_frequency": frequency,
    }
    payload["frames"].append(frame)
    with pytest.raises(ValueError, match="invalid continuation frame relationship"):
        managym.parse_continuation_frames_json(json.dumps(payload["frames"]))


def test_a_copy_and_sacrifices_this_turn_are_stated() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    _, ogre = state["agent_permanents"]
    ogre["copy"] = {
        "registry_key": ogre["registry_key"],
        "name": "Gray Ogre",
        "exceptions": [
            {
                "modification": "Nonlegendary",
                "duration": "Indefinite",
                "timestamp": ogre["id"],
            }
        ],
    }
    state["agent"]["turn_history"] = {"permanents_sacrificed": 2}
    text = render_decision(_redigest(payload)).text
    assert "; copy of D" in text and ", except isn't legendary" in text
    assert "This turn: sacrificed 2 permanents." in text
    assert "copy of" not in decision.text
    assert "This turn:" not in decision.text


@pytest.mark.parametrize("historical", (False, True))
def test_card_line_uses_the_observed_flag_without_rederiving_it_from_effects(
    historical: bool,
) -> None:
    """Conflicting injected data proves the renderer reads the engine's flag.

    Rust observability tests prove real Nonlegendary effects clear that flag;
    text rendering must not recalculate it from the permanent's effect list.
    """
    env = priority_root((), ("Mountain", "Gray Ogre"))
    decision = capture_text_decision(env)
    payload = json.loads(decision.capture_json)
    state = payload["observation"]["viewer_state"]
    _, ogre = state["agent_permanents"]
    ogre["effects"] = [
        {"modification": "Nonlegendary", "duration": "EndOfTurn", "timestamp": 90}
    ]
    if historical:
        state.pop("shared_effects")
    else:
        incarnation = next(
            link["incarnation"]
            for link in payload["objects"].values()
            if link.get("permanent_id") == ogre["id"]
        )
        state["shared_effects"] = [
            {
                "effect": ogre["effects"][0],
                "controller_id": state["agent"]["id"],
                "source": None,
                "members": [
                    {
                        "target": {"object_id": ogre["id"], "incarnation": incarnation},
                        "order": 0,
                    }
                ],
            }
        ]
    ogre_card = ogre["card"]
    assert "legendary no" in decision.text
    ogre_card["is_legendary"] = True
    text = render_decision(_redigest(payload)).text
    card_line = next(
        line
        for line in text.splitlines()
        if "[D" in line and "Gray Ogre" in line and "owner" in line
    )
    assert "legendary yes" in card_line
    prefix = "; effect" if historical else "Effect 1:"
    assert f"{prefix} until end of turn: isn't legendary" in text


def test_joo_dee_surveil_and_copy_play_through_the_text_decision() -> None:
    """A surveil obligation (code 22) captures as text; resolving Joo Dee
    leaves a token stated as a copy and one sacrifice this turn."""
    env = priority_root((), ("Swamp", "Joo Dee, One of Many"))
    decision = capture_text_decision(env)
    activate = next(
        a
        for a in decision.actions
        if "Activate" in a.description and "Joo Dee" in a.description
    )
    submit_response(env, decision, activate.reference)
    for _ in range(8):
        decision = capture_text_decision(env)
        if "Stage: surveil." in decision.text:
            break
        submit_response(env, decision, decision.actions[0].reference)
    else:
        raise AssertionError("surveil decision not reached")
    assert "suspended decision" in decision.text and "; surveil" in decision.text
    keep = next(a for a in decision.actions if "Keep on top" in a.description)
    submit_response(env, decision, keep.reference)

    decision = capture_text_decision(env)
    source = decision.text.split("Source: ", 1)[1].split(" ", 1)[0]
    original = next(
        a
        for a in decision.actions
        if f"Select {source} " in a.description and "Sacrifice" in a.description
    )
    submit_response(env, decision, original.reference)
    text = capture_text_decision(env).text
    assert "; copy of D" in text
    assert (
        "This turn: sacrificed 1 permanent; had 1 creature they controlled die; "
        "had 1 permanent they controlled leave the battlefield (1 nonland); surveilled; "
        "created 1 token." in text
    )


def test_t6_payment_search_and_timing_context_have_text_meaning() -> None:
    env = priority_root((), ("Mountain", "Gray Ogre"))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    _, ogre = state["agent_permanents"]
    ogre["transforms"] = 2
    source = {"object": ogre["id"], "definition": ogre["registry_key"], "player": None}
    frame: dict[str, object] = {
        "kind": 3,
        "decision": 0,
        "parent": None,
        "controller": state["agent"]["player_index"],
        "source": source,
        "mode": None,
        "ability": 1,
        "kicked": False,
        "active_clause": None,
        "targets": [],
        "context": None,
        "sacrifice": None,
        "cost": None,
        "hybrid": [],
        "lesson": False,
        "waterbend": False,
        "can_decline": False,
        "mana_outputs": [],
        "resolutions_this_turn": 0,
    }
    payload["frames"] = [
        frame | {"x": 6, "source_transforms": 1, "inherited_from": source},
        frame | {"trigger_damage": 3},
        frame | {"kind": 6, "decision": 24, "can_decline": True},
        frame | {"kind": 6, "decision": 25, "mode": 2, "can_decline": True},
        frame | {"kind": 10, "decision": 7, "delayed_frequency": 1},
        frame | {"kind": 11, "mode": 0},
        frame | {"kind": 12, "mode": 1, "attackers": "land creatures"},
    ]
    text = render_decision(_redigest(payload)).text
    for meaning in (
        "X = 6",
        "triggering event dealt 3 damage",
        "transformed 2 times",
        "source inherits abilities from",
        "choose optional payment X",
        "may exile up to 2 more cards",
        "its controller's end step",
        "fires once; consumed on matching event",
        "no stated expiry",
        "scheduled turn 1",
        "only land creatures may attack",
    ):
        assert meaning in text


def test_waves_of_aggression_extra_combat_states_its_followup_main_phase() -> None:
    env = priority_root((), ("Mountain",))
    payload = json.loads(capture_text_decision(env).capture_json)
    state = payload["observation"]["viewer_state"]
    [mountain] = state["agent_permanents"]
    frame = {
        "kind": 12,
        "decision": 0,
        "parent": None,
        "controller": state["agent"]["player_index"],
        "source": {
            "object": mountain["id"],
            "definition": mountain["registry_key"],
            "player": None,
        },
        "mode": 0,
        "ability": 0,
        "kicked": False,
        "active_clause": None,
        "targets": [],
        "context": None,
        "sacrifice": None,
        "cost": None,
        "hybrid": [],
        "lesson": False,
        "waterbend": False,
        "can_decline": False,
        "mana_outputs": [],
        "resolutions_this_turn": 0,
    }
    payload["frames"] = [frame]
    assert "followed by" not in render_decision(_redigest(payload)).text
    payload["frames"] = [frame | {"decision": 1}]
    assert (
        "followed by an additional main phase"
        in render_decision(_redigest(payload)).text
    )


def _play_until(env: managym.Env, picks: tuple[str, ...], marker: str) -> TextDecision:
    """Take each named offer when it appears, otherwise do the quiet thing,
    until the decision text states `marker`."""
    waiting = list(picks)
    for _ in range(60):
        decision = capture_text_decision(env)
        if marker in decision.text:
            return decision
        offers = [action.description for action in decision.actions]
        chosen = next(
            (i for i, text in enumerate(offers) if waiting and waiting[0] in text),
            None,
        )
        if chosen is None:
            chosen = next(
                (
                    i
                    for i, text in enumerate(offers)
                    if text.startswith(("Pass", "Do not"))
                ),
                0,
            )
        else:
            waiting.pop(0)
        submit_response(env, decision, decision.actions[chosen].reference)
    raise AssertionError(f"never reached {marker!r}")


def test_full_throttle_queued_combats_state_no_intervening_main_phase() -> None:
    env = priority_root(("Full Throttle",), ("Mountain",) * 6)
    decision = _play_until(env, ("(Full Throttle)",), "no intervening main phase")
    assert "followed by an additional main phase" not in decision.text


def test_an_embalmed_token_states_that_it_has_no_mana_cost() -> None:
    env = priority_root(
        ("Lightning Bolt",),
        ("Cursecloth Wrappings", "Gray Ogre") + ("Mountain",) * 6,
    )
    picks = (
        "(Lightning Bolt)",
        "(Gray Ogre)",
        "(Cursecloth Wrappings)",
        "(Gray Ogre)",
    )
    # The granted ability is printed in full while the card still has it.
    granted = _play_until(env, picks, "This gains ‘{2}{R}, Exile this: ")
    assert "Activate only from your graveyard. Activate only as a sorcery’" in (
        granted.text
    )
    assert "ActivatedAbilityDefinition" not in granted.text

    picks = ("(Gray Ogre); ability",)
    _play_until(env, picks, "is also Zombie and has no mana cost")


def test_mimeoplasm_entry_exile_choice_reaches_text() -> None:
    env = priority_root(
        ("Lightning Bolt", "Mimeoplasm, Revered One"),
        ("Gray Ogre", "Mountain", "Forest", "Swamp", "Island", "Swamp", "Island"),
    )
    picks = ("(Lightning Bolt)", "(Gray Ogre)", "(Mimeoplasm", "X = 1")
    decision = _play_until(env, picks, "Choose cards to exile as this enters")
    assert any("Gray Ogre" in action.description for action in decision.actions)

    # The retained `{2}` stays readable on the stack and on the copy.
    activation = "(Mimeoplasm, Revered One); ability"
    picks = ("Gray Ogre", activation, "(Gray Ogre)")
    stacked = _play_until(env, picks, "copy of D")
    assert "This gains ‘{2}: " in stacked.text
    assert "ActivatedAbilityDefinition" not in stacked.text
    _assert_policy_input_holds_the_decision(env, stacked)
    decision_surface_view(env, env.current_agent_index())


def test_sozin_search_plays_through_text_policy_and_academy_projection() -> None:
    env = priority_root(("The Rise of Sozin",), ("Swamp",) * 6, opponent=("Gray Ogre",))
    raw = env.scenario_refresh()
    casted = False
    for _ in range(100):
        actions = raw.action_space.actions
        name = next(
            (
                i
                for i, action in enumerate(actions)
                if action.description == "Name Gray Ogre"
            ),
            None,
        )
        if name is not None:
            decision = capture_text_decision(env)
            assert len(decision.actions) == len(actions) <= 64
            submit_response(env, decision, decision.actions[name].reference)
            break
        group = next(
            (
                i
                for i, action in enumerate(actions)
                if action.name_group is not None
                and (action.description or "")
                .removeprefix("Names ")
                .split(" through ")[0]
                <= "Gray Ogre"
                <= (action.description or "").split(" through ")[-1]
            ),
            None,
        )
        if group is not None:
            # Choosing a group of names is an ordinary text decision too.
            decision = capture_text_decision(env)
            assert "Choosing a group names nothing" in decision.text
            assert len(decision.actions) == len(actions) <= 64
            submit_response(env, decision, decision.actions[group].reference)
            raw = env.observation_for_player(env.current_agent_index())
            continue
        cast = next(
            (
                i
                for i, action in enumerate(actions)
                if not casted
                and action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
            ),
            None,
        )
        target = next(
            (
                i
                for i, action in enumerate(actions)
                if action.action_type == managym.ActionEnum.CHOOSE_TARGET
                and raw.opponent.id in action.focus
            ),
            None,
        )
        quiet = next(
            (
                i
                for i, action in enumerate(actions)
                if action.action_type
                in (
                    managym.ActionEnum.PRIORITY_PASS_PRIORITY,
                    managym.ActionEnum.DECLINE_CHOICE,
                )
            ),
            0,
        )
        casted |= cast is not None
        raw, *_ = env.step(
            cast if cast is not None else target if target is not None else quiet
        )
    else:
        raise AssertionError("Sozin's name choice was not reached")
    viewer = env.current_agent_index()
    raw = env.observation_for_player(viewer)
    decision = capture_text_decision(env)
    assert "search named cards" in decision.text
    inspected_ids = {card.id for card in raw.opponent_cards if int(card.zone) in (0, 1)}
    assert inspected_ids
    projection = decision_surface_view(env, viewer)
    assert {card["id"] for card in projection["agent"]["inspected"]} == inspected_ids
    assert not projection["opponent"]["hand"]
    assert not decision_surface_view(env, 1 - viewer)["agent"].get("inspected")
    valid = observation_arrays(ObservationSpace(), raw)["actions_valid"]
    assert int(np.count_nonzero(valid)) == len(raw.action_space.actions)
    stop = next(
        action
        for action in decision.actions
        if "Stop searching and shuffle" in action.description
    )
    submit_response(env, decision, stop.reference)
    assert not decision_surface_view(env, viewer)["agent"].get("inspected")


def _assert_policy_input_holds_the_decision(
    env: managym.Env, decision: TextDecision
) -> managym.Observation:
    """The decision's viewer observation encodes with every legal action valid."""
    # Read the native observation: captured viewer JSON omits continuation frames.
    viewer = DecisionInput.model_validate_json(decision.capture_json).observation.viewer
    observation = env.observation_for_player(viewer)
    encoded = observation_arrays(ObservationSpace(ObservationConfig()), observation)
    valid = int(np.count_nonzero(encoded["actions_valid"]))
    assert valid == len(observation.action_space.actions)
    return observation


def test_accumulate_wisdom_ordering_reaches_text_commands_and_policy_input() -> None:
    env = priority_root(("Accumulate Wisdom",), ("Island", "Island"))
    decision = capture_text_decision(env)
    cast = next(a for a in decision.actions if "Cast" in a.description)
    submit_response(env, decision, cast.reference)
    for _ in range(8):
        decision = capture_text_decision(env)
        if "Stage: private inspection." in decision.text:
            break
        submit_response(env, decision, decision.actions[0].reference)
    else:
        raise AssertionError("inspection decision not reached")
    assert len(decision.actions) == 3
    submit_response(env, decision, decision.actions[0].reference)
    decision = capture_text_decision(env)
    assert "Stage: order library bottom." in decision.text
    assert "; order library bottom" in decision.text
    assert (
        "Choose which remaining card to draw first among these cards." in decision.text
    )
    assert "The whole order goes on the bottom after the final choice." in decision.text
    assert len(decision.actions) == 2
    assert all(
        "next on the bottom" in action.description for action in decision.actions
    )
    observation = _assert_policy_input_holds_the_decision(env, decision)
    assert any(
        frame.kind == 6 and frame.decision == 23 for frame in observation.continuation
    )
    for action in decision.actions:
        _replay_text_choice(env, action.reference)


def _inspection_position(
    library: tuple[str, ...], spells: tuple[str, ...], lands: int
) -> managym.Env:
    env = managym.Env(seed=23)
    deck = dict.fromkeys((*spells, *library), 1)
    deck["Island"] = lands + 1
    raw, _ = env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("a", deck),
                managym.PlayerConfig("b", {"Mountain": 20}),
            ],
            decklists="closed",
            mana_payment=("auto", "auto"),
        )
    )
    keep_opening_hands(env, raw)
    env.scenario_clear_hand(0)
    for name in library:
        env.scenario_force_card_in_hand(0, name)
    env.scenario_clear_hand(0)
    for _ in range(lands):
        env.scenario_force_battlefield(0, "Island", ready=True)
    for name in (*spells, "Island"):
        env.scenario_force_card_in_hand(0, name)
    env.scenario_refresh()
    return env


def _lightshell_surveil(first: str, second: str) -> managym.Env:
    env = _inspection_position((first, second), ("Lightshell Duo",), 4)
    _choose(env, "Cast ")
    return env


@pytest.mark.parametrize(("stage", "count"), [("surveil", 3), ("order library top", 2)])
def test_lightshell_duo_private_choices_reach_each_viewer(
    stage: str, count: int
) -> None:
    names = ("Gray Ogre", "Hill Giant")
    orders = (names, names[::-1])
    roots = [_lightshell_surveil(*order) for order in orders]
    space = ObservationSpace()
    for env, order in zip(roots, orders, strict=True):
        if stage == "order library top":
            _choose(env, "Keep on top")
        assert env.current_agent_index() == 0
        decision = capture_text_decision(env)
        assert f"Stage: {stage}." in decision.text
        own = env.observation_for_player(0)
        cards = [c for c in own.agent_cards if c.zone == managym.ZoneEnum.LIBRARY]
        assert [c.characteristics.name for c in cards] == list(order)
        inspected = decision_surface_view(env, 0)["agent"]["inspected"]
        assert [c["id"] for c in inspected] == [c.id for c in cards]
        rows = observation_arrays(space, own)
        assert len(decision.actions) == np.count_nonzero(rows["actions_valid"]) == count
        focus = rows["action_focus"][:2, 0]
        assert min(focus) >= 0 and focus[0] != focus[1]
        for name, action in zip(order, decision.actions[:2], strict=True):
            assert name in action.description

    left, right = roots
    other = left.semantic_observation_json(1)
    assert other == right.semantic_observation_json(1)
    table = decision_surface_view(left, 1)
    assert table == decision_surface_view(right, 1)
    for name in names:
        assert name not in other and name not in json.dumps(table)
    with pytest.raises(managym.AgentError, match="no active decision"):
        left.capture_decision(1)
    left_rows, right_rows = [
        observation_arrays(space, env.observation_for_player(1)) for env in roots
    ]
    assert not left_rows["actions_valid"].any()
    for key in left_rows:
        np.testing.assert_array_equal(left_rows[key], right_rows[key], err_msg=key)


def _assert_private_library(env: managym.Env, expected: dict[int, str]) -> None:
    decision = capture_text_decision(env)
    definitions = DecisionInput.model_validate_json(decision.capture_json).definitions
    keys = {card.name: int(key) for key, card in definitions.items()}
    facts = {position: keys[name] for position, name in expected.items()}
    space = ObservationSpace()
    own = env.observation_for_player(0)
    assert own.agent.known_library == facts
    rows = observation_arrays(space, own)["known_library"][0]
    assert [(key, pos) for key, pos in rows if pos] == [
        (key + 1, pos + 1) for pos, key in sorted(facts.items())
    ]
    for pos, name in expected.items():
        label = next(
            line.split(" — ")[0]
            for line in decision.text.splitlines()
            if f" — {name}." in line
        )
        assert f"Known library position {pos + 1} from top: {label}." in decision.text
    other = env.observation_for_player(1)
    assert not other.opponent.known_library
    assert not observation_arrays(space, other)["known_library"][1].any()
    table = decision_surface_view(env, 1)
    assert not table["agent"].get("inspected")
    for name in set(expected.values()) - {"Mountain"}:  # Seat 1 plays Mountains.
        assert name not in env.semantic_observation_json(1)
        assert name not in json.dumps(table)


def test_lightshell_duo_reorders_only_the_inspected_prefix() -> None:
    library = ("Gray Ogre", "Hill Giant", "Forest", "Plains", "Mountain", "Swamp")
    env = _inspection_position(library, ("Lightshell Duo", "Accumulate Wisdom"), 6)
    for wording in (
        "Accumulate Wisdom",
        "Gray Ogre",
        "Hill Giant",
        "Lightshell Duo",
        "Keep on top",
    ):
        _choose(env, wording)
    for index, action in enumerate(capture_text_decision(env).actions):
        branch = _replay_text_choice(env, action.reference)
        top = ("Plains", "Mountain")
        _assert_private_library(
            branch, {0: top[index], 1: top[1 - index], 3: "Hill Giant", 4: "Forest"}
        )


def test_lightshell_duo_replays_every_surveil_choice() -> None:
    names = ("Gray Ogre", "Hill Giant")
    root = _lightshell_surveil(*names)
    mill_first, mill_second, keep = capture_text_decision(root).actions
    for milled, kept, action in (
        (*names, mill_first),
        (*names[::-1], mill_second),
    ):
        branch = _replay_text_choice(root, action.reference)
        assert milled not in branch.semantic_observation_json(1)
        mill_other, finish = capture_text_decision(branch).actions
        for choice, expected in [(mill_other, set(names)), (finish, {milled})]:
            committed = _replay_text_choice(branch, choice.reference)
            assert {
                c.characteristics.name
                for c in committed.observation_for_player(1).opponent_cards
                if c.zone == managym.ZoneEnum.GRAVEYARD
            } == expected
            if choice == finish:
                _assert_private_library(committed, {0: kept})

    order = _replay_text_choice(root, keep.reference)
    for ordered, choice in zip(
        (names, names[::-1]), capture_text_decision(order).actions, strict=True
    ):
        branch = _replay_text_choice(order, choice.reference)
        _assert_private_library(branch, dict(enumerate(ordered)))


def test_suki_hand_power_reaches_text_and_policy_input() -> None:
    env = priority_root(("Suki, Kyoshi Warrior",), ("Plains", "Gray Ogre", "Gray Ogre"))
    decision = capture_text_decision(env)
    assert any(
        "Suki, Kyoshi Warrior" in line and "power/toughness 2/4" in line
        for line in decision.text.splitlines()
    )
    _assert_policy_input_holds_the_decision(env, decision)


def test_shared_mill_selection_reaches_text_commands_and_policy_input() -> None:
    env = priority_root(("Ostrich-Horse",), ("Forest", "Forest", "Forest"))
    decision = capture_text_decision(env)
    cast = next(a for a in decision.actions if "Cast" in a.description)
    submit_response(env, decision, cast.reference)
    for _ in range(12):
        decision = capture_text_decision(env)
        if "Stage: select cards." in decision.text:
            break
        submit_response(env, decision, decision.actions[0].reference)
    else:
        raise AssertionError("shared selection not reached")
    assert "; select cards" in decision.text
    assert "may select up to 1 more cards" in decision.text
    assert len(decision.actions) >= 2
    observation = _assert_policy_input_holds_the_decision(env, decision)
    assert any(
        frame.kind == 6 and frame.decision == 28 and frame.can_decline
        for frame in observation.continuation
    )
    assert render_decision(decision.capture_json).text == decision.text
    outcomes = {
        _replay_text_choice(env, action.reference).state_digest()
        for action in decision.actions
    }
    assert len(outcomes) >= 2


def test_decision_memory_text_lists_every_record_and_snapshot_once() -> None:
    # A whole-game log repeats the same untapped sources at many choices; the
    # prompt must keep every record without repeating their rules snapshots,
    # or ordinary games pass the default budget after about 120 decisions.
    env = managym.Env(seed=0, decision_memory=True)
    raw, _ = env.reset(Match().to_rust())
    keep_opening_hands(env, raw)
    rng = random.Random(0)
    for _ in range(160):
        if not env.action_count():
            break
        env.step(rng.randrange(env.action_count()))
    viewer = env.current_agent_index()
    memory = read_records(env.observation_for_player(viewer).decision_memory_json())
    text = capture_text_decision(env).text
    history, snapshots = text.split("Decision history, chronological")[1].split(
        "Historical rules snapshots:\n"
    )
    numbered = [line for line in history.splitlines() if line[:1].isdigit()]
    assert len(numbered) == len(memory) > 50
    described = {
        reference.description
        for record in memory
        for reference in (
            *record.context.mana_sources,
            *record.response,
            *record.choice.references,
        )
        if reference.description
    }
    table = snapshots.split("\n\n")[0].splitlines()
    assert sorted(line.split(" — ", 1)[1] for line in table) == sorted(described)
    assert all(text.count(description) == 1 for description in described)


def test_decision_memory_text_reference_alias_preserves_historical_status() -> None:
    from manabot.semantic.text_observation import _memory_lines
    from managym.decision_memory import DecisionReference

    env = managym.Env(seed=0, decision_memory=True)
    env.reset(Match().to_rust())
    for _ in range(12):
        env.step(0)
    records = read_records(env.observation_for_player(1).decision_memory_json())
    reference = DecisionReference(
        role=2,
        definition=None,
        appearance=None,
        name="historical source",
        description="historical rules",
        power=2,
        toughness=3,
        tapped=False,
        ready=True,
        attacking=False,
        blocking=False,
        program=[],
        mana=[],
    )
    first = records[0].model_copy(
        update={
            "response": [reference, reference],
        }
    )
    second = first.model_copy(
        update={
            "ordinal": 1,
            "response": [reference.model_copy(update={"tapped": True})],
        }
    )
    text = "\n".join(_memory_lines([first, second]))
    assert "Response: 2× M" in text
    assert text.count("historical source") == 2
    assert "status ready" in text and "status tapped, ready" in text
    assert text.count("historical rules") == 1


def _assert_memory_contexts(text: str, memory: list[DecisionRecord]) -> None:
    """Read the documented changes independently and recover every native value."""
    history = text.split("Decision history, chronological")[1].split(
        "Historical reference snapshots:"
    )[0]
    lines = [line for line in history.splitlines() if line[:1].isdigit()]
    assert len(lines) == len(memory)
    reference_table = text.split("Historical reference snapshots:\n")[1].split(
        "\n\nHistorical rules snapshots:"
    )[0]
    references = dict(line.split(" — ", 1) for line in reference_table.splitlines())
    rules_table = (
        text.split("Historical rules snapshots:")[1].lstrip("\n").split("\n\n")[0]
    )
    rules = dict(line.split(" — ", 1) for line in rules_table.splitlines())
    context: dict[str, str] = {}
    for line, record in zip(lines, memory, strict=True):
        heading, *parts = line.split("; ")
        assert (
            heading
            == f"{record.ordinal + 1}. {record.kind}/{record.choice.kind or 'unavailable'}"
        )
        values = dict(part.split(": ", 1) for part in parts)
        assert values.pop("actor") == ("You" if record.actor == 1 else "Opponent")
        assert values.pop("count") == str(record.count)
        assert values.pop("span") == f"{record.first_position}..{record.last_position}"
        for name in ("turn", "phase", "step", "life", "hand", "board", "mana"):
            if name in values:
                context[name] = values.pop(name)
        native = record.context
        assert context["turn"] == str(native.turn)
        assert context["phase"] == str(native.phase)
        assert context["step"] == str(native.step)
        assert context["life"] == "/".join(map(str, native.life))
        assert context["hand"] == "/".join(map(str, native.hand))
        assert context["board"] == " | ".join(
            "/".join(map(str, row)) for row in native.board_counts
        )
        for value, group in (
            (context["mana"], native.mana_sources),
            (values.pop("Response"), record.response),
            (values.pop("Chosen subjects"), record.choice.references),
        ):
            expanded: list[str] = []
            if value != "none":
                for item in value.split(", "):
                    count, key = item.split("× ") if "× " in item else ("1", item)
                    expanded.extend([references[key]] * int(count))
            assert len(expanded) == len(group)
            for description, ref in zip(expanded, group, strict=True):
                match = re.fullmatch(
                    r"(.*?) \((H[0-9]+|rules snapshot unavailable); role (.*?); "
                    r"P/T (-?[0-9]+)/(-?[0-9]+); status (.*?); untapped mana (.*?)\)",
                    description,
                )
                assert match is not None
                name, snapshot, role, power, toughness, status, mana = match.groups()
                assert name == (ref.name or "unavailable")
                assert rules.get(snapshot, "") == ref.description
                assert role == ("none", "You", "Opponent")[ref.role]
                assert (int(power), int(toughness)) == (ref.power, ref.toughness)
                assert status == (
                    ", ".join(
                        label
                        for label, enabled in zip(
                            ("tapped", "ready", "attacking", "blocking"),
                            (ref.tapped, ref.ready, ref.attacking, ref.blocking),
                            strict=True,
                        )
                        if enabled
                    )
                    or "none"
                )
                assert mana == (
                    " or ".join(
                        "".join(
                            f"{{{symbol}}}" * amount
                            for symbol, amount in zip(
                                "WUBRGC",
                                alternative,
                                strict=True,
                            )
                        )
                        or "nothing"
                        for alternative in ref.mana
                    )
                    or "none"
                )
        assert values == {
            label: str(value)
            for label, value in (
                ("mode", record.choice.mode),
                ("ability", record.choice.ability),
                ("named", record.choice.named),
                ("declared", record.choice.declared),
            )
            if value is not None
        }


@pytest.mark.parametrize("disclosure", ["open", "closed"])
def test_distinct_long_game_decision_memory_fits_default_text_budget(
    disclosure: Literal["open", "closed"],
) -> None:
    # Fixed native setup with a long library and peaceful play. Every record is
    # emitted by this game, with changing turn/step/hand/board/source snapshots;
    # no repeated prefix or hand-written chronological records size this proof.
    env = managym.Env(seed=7, decision_memory=True)
    deck = {
        "Mountain": 40,
        "Island": 20,
        "Gray Ogre": 30,
        "Hill Giant": 30,
        "Wind Drake": 30,
        "Boggart Brute": 30,
        "Shivan Dragon": 20,
    }
    configs = [managym.PlayerConfig(name, deck) for name in ("a", "b")]
    env.reset(managym.GameSetup(configs, decklists=disclosure))
    remaining = [595, 1024]
    for step in range(2500):
        assert env.action_count(), "long-game setup ended before the size proof"
        actor = env.current_agent_index()
        obs = env.observation_for_player(actor)
        if step % 50 == 0:
            memory = read_records(obs.decision_memory_json())
            if len(memory) >= remaining[0]:
                decision = capture_text_decision(env)
                _assert_memory_contexts(decision.text, memory)
                assert len(decision.text.encode()) <= 262_144
                # Hundreds of distinct contexts, rather than cycling a short prefix.
                assert (
                    len({r.context.model_dump_json() for r in memory})
                    > remaining[0] // 2
                )
                assert render_decision(decision.capture_json).text == decision.text
                with pytest.raises(RepresentationOverflow):
                    render_decision(decision.capture_json, max_bytes=1000)
                remaining.pop(0)
                if not remaining:
                    break
        actions = obs.action_space.actions
        build = [
            i
            for i, action in enumerate(actions)
            if action.action_type
            in (
                managym.ActionEnum.PRIORITY_PLAY_LAND,
                managym.ActionEnum.PRIORITY_CAST_SPELL,
            )
            and len(obs.agent_permanents) < 14
        ]
        peaceful = [
            i
            for i, action in enumerate(actions)
            if action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
            or (
                action.action_type == managym.ActionEnum.DECLARE_ATTACKER
                and action.declared is False
            )
        ]
        env.step((build or peaceful or [0])[0])
    assert not remaining


def test_decision_memory_context_changes_and_empty_choices() -> None:
    from manabot.semantic.text_observation import _memory_lines
    from managym.decision_memory import DecisionReference

    env = managym.Env(seed=0, decision_memory=True)
    env.reset(Match().to_rust())
    for _ in range(12):
        env.step(0)
    record = read_records(env.observation_for_player(1).decision_memory_json())[0]
    reference = DecisionReference(
        role=2,
        definition=None,
        appearance=None,
        name=None,
        description="",
        power=-2,
        toughness=0,
        tapped=True,
        ready=False,
        attacking=True,
        blocking=True,
        program=[],
        mana=[(1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 2)],
    )
    first = record.model_copy(
        update={
            "context": record.context.model_copy(update={"mana_sources": [reference]}),
            "response": [reference, reference],
            "choice": record.choice.model_copy(
                update={
                    "mode": 0,
                    "ability": 0,
                    "named": "Island",
                    "declared": False,
                    "references": [reference],
                }
            ),
        }
    )
    second = first.model_copy(
        update={
            "ordinal": 1,
            "count": 3,
            "first_position": 1,
            "last_position": 3,
            "context": first.context.model_copy(
                update={
                    "turn": 99,
                    "phase": 4,
                    "step": 11,
                    "life": (-1, 0),
                    "hand": (0, 0),
                    "board_counts": ((0,) * 8, (0,) * 8),
                    "mana_sources": [],
                }
            ),
            "response": [],
            "choice": record.choice.model_copy(
                update={
                    "kind": None,
                    "mode": None,
                    "ability": None,
                    "named": None,
                    "declared": None,
                    "references": [],
                }
            ),
        }
    )
    third = second.model_copy(update={"ordinal": 2})
    text = "\n".join(_memory_lines([first, second, third]))
    _assert_memory_contexts(text, [first, second, third])
    assert "mana: none" in text
    assert "Response: none; Chosen subjects: none" in text
    third_line = next(line for line in text.splitlines() if line.startswith("3. "))
    assert all(
        f"{label}:" not in third_line
        for label in ("turn", "phase", "step", "life", "hand", "board", "mana")
    )


def test_curated_long_game_decision_memory_preserves_distinct_snapshots() -> None:
    manifest = json.loads(
        Path(
            "managym/academy/packs/tla-ur-lessons-vs-gw-allies/v2/manifest.json"
        ).read_text()
    )
    matchup = manifest["matchup"]
    env = managym.Env(seed=14, decision_memory=True)
    raw, _ = env.reset(
        [
            managym.PlayerConfig(role, matchup[role]["cards"])
            for role in ("hero", "villain")
        ]
    )
    keep_opening_hands(env, raw)
    action_type = managym.ActionEnum
    for step in range(1000):
        actor = env.current_agent_index()
        assert actor is not None, "curated game ended before the memory check"
        obs = env.observation_for_player(actor)
        if step % 25 == 0:
            memory = read_records(obs.decision_memory_json())
            if len(memory) >= 400:
                break
        # Develop both boards and keep the game live by declining attacks.
        actions = obs.action_space.actions
        develop = [
            i
            for i, action in enumerate(actions)
            if action.action_type == action_type.PRIORITY_PLAY_LAND
            or (
                action.action_type == action_type.PRIORITY_CAST_SPELL
                and len(obs.agent_permanents) < 16
            )
        ]
        peaceful = [
            i
            for i, action in enumerate(actions)
            if action.action_type
            in (action_type.PRIORITY_PASS_PRIORITY, action_type.LEARN_TAKE_LESSON)
            or (
                action.action_type == action_type.DECLARE_ATTACKER
                and action.declared is False
            )
        ]
        env.step((develop or peaceful or [0])[0])
    else:
        pytest.fail("curated game did not build a 400-record history")
    decision = capture_text_decision(env)
    _assert_memory_contexts(decision.text, memory)
    assert len({r.context.model_dump_json() for r in memory}) > 250
    assert (
        len(
            {
                ref.model_dump_json()
                for r in memory
                for ref in (
                    *r.context.mana_sources,
                    *r.response,
                    *r.choice.references,
                )
            }
        )
        > 50
    )
    assert len(decision.text.encode()) < 180_000


def test_manual_mana_sources_reach_text_commands_and_policy_input() -> None:
    env = priority_root(("Gray Ogre",), ("Mountain", "Mountain", "Forest", "Forest"))
    priority = capture_text_decision(env)
    cast = next(action for action in priority.actions if "Cast" in action.description)
    submit_response(env, priority, cast.reference)
    payment = capture_text_decision(env)
    source = next(
        action
        for action in payment.actions
        if "Tap for mana" in action.description and "Forest" in action.description
    )
    assert any(
        "Pay the offered cost" in action.description for action in payment.actions
    )
    assert len(payment.actions) == 3
    active = env.decision(0)
    assert active is not None
    assert [len(offer.aliases) for offer in active.offers] == [1, 1, 0]
    _assert_policy_input_holds_the_decision(env, payment)
    submit_response(env, payment, source.reference)
    following = capture_text_decision(env)
    assert "Tap for mana" in following.text
    before = env.state_digest()
    with pytest.raises(SemanticContractError):
        submit_response(env, payment, source.reference)
    assert env.state_digest() == before


@pytest.mark.parametrize("restricted", [False, True])
def test_payment_progress_reaches_text_tensor_and_scene_without_spending(
    restricted: bool,
) -> None:
    from manabot.semantic.learning import TOKEN_KINDS
    from managym._managym import _scene
    from tests.fixtures.scene_nodes import ask_terms, mana_remaining, word

    env = priority_root(
        ("Lightning Strike",),
        ("White Lotus Hideout", "Mountain", "Forest"),
        mana_floats="all",
    )

    def play(label: str) -> None:
        (offer,) = [
            offer
            for offer in describe_actions(env.decision_observation())
            if offer["description"] == label
        ]
        env.step(offer["index"])

    if restricted:
        play("Tap White Lotus Hideout for any color (Lesson or Shrine spells only)")
        play("Add {U} (Lesson or Shrine spells only)")
    play("Cast Lightning Strike")
    play("Target Villain")
    payer = env.current_agent_index()

    def check(remaining: str, floating: str, amount: int) -> None:
        digest = env.state_digest()
        decision = capture_text_decision(env)
        assert f"{remaining} left · {floating} floating" in decision.text
        context = decision_surface_view(env, payer)["decision_context"]
        assert context["mana_cost"] == "{1}{R}"
        assert context["mana_progress"] == {
            "remaining": remaining,
            "floating": floating,
        }
        assert not context.get("paid")
        other = decision_surface_view(env, 1 - payer)["decision_context"]
        assert not other or "mana_progress" not in other
        obs = env.decision_observation()
        rows = observation_arrays(ObservationSpace(), obs)["relations"]
        kind = column("relations", "frame_kind")
        header = column("relations", "kind")
        (announcement,) = rows[(rows[:, kind] == 4) & (rows[:, header] == 1)]
        assert announcement[column("relations", "mana_remaining")] == amount
        assert announcement[column("relations", "mana_red")] == 1
        retained = managym.Observation.from_json(
            obs.toJSON(), continuation_json=obs.continuation_json()
        )
        retained_rows = observation_arrays(ObservationSpace(), retained)["relations"]
        np.testing.assert_array_equal(
            rows[:, column("relations", "mana_remaining")],
            retained_rows[:, column("relations", "mana_remaining")],
        )
        for card_frames in (False, True):
            scene = _scene(env, card_frames=card_frames)
            terms = ask_terms(scene)
            assert terms[terms.index(word("field", "mana_value")) + 1] == (
                TOKEN_KINDS["integer"],
                2,
            )
            assert mana_remaining(scene) == amount
        assert env.state_digest() == digest

    check("{1}{R}", "{U}" if restricted else "{0}", 2)
    play("Tap Mountain for {R}")
    check("{1}", "{U}{R}" if restricted else "{R}", 1)


def test_drake_hatcher_text_and_decision_context_show_pending_damage() -> None:
    env = priority_root((), ("Drake Hatcher",))
    for _ in range(32):
        decision = capture_text_decision(env)
        capture = DecisionInput.model_validate_json(decision.capture_json)
        if any(frame.triggering_amount for frame in capture.frames):
            assert "triggering amount 1" in decision.text
            label = "Put that many (1) incubation counters"
            assert label in decision.text
            for viewer in (0, 1):
                view = decision_surface_view(env, viewer)
                (entry,) = view["stack_objects"]
                assert label in entry["label"]
                pending = view["decision_context"].get("pending", [])
                if viewer == env.current_agent_index():
                    assert "Drake Hatcher triggered on an event amount of 1." in pending
                else:
                    assert pending == []
            return
        assert capture.observation.decision is not None
        action = next(
            text_action
            for offer, text_action in zip(
                capture.observation.decision.offers, decision.actions, strict=True
            )
            if offer["verb"] == "pass_priority"
            or text_action.description.startswith("Attack with ")
        )
        submit_response(env, decision, action.reference)
    pytest.fail("Drake Hatcher did not deal combat damage")


def test_live_warp_route_and_exile_gate_reach_text_and_academy() -> None:
    env = priority_root(("Bygone Colossus",), ("Plains",) * 9)
    caster = env.current_agent_index()
    first_turn = env.observation_for_player(caster).turn.turn_number
    decision = capture_text_decision(env)
    assert sum(a.description.startswith("Cast ") for a in decision.actions) == 2
    _choose(env, "with warp for {3}")

    for _ in range(100):
        obs = env.observation_for_player(caster)
        card = next((card for card in obs.agent_cards if card.cast_permissions), None)
        if card is not None and card.cast_permissions[0].after_turn is not None:
            break
        decision = capture_text_decision(env)
        action = next(
            (a for a in decision.actions if a.description == "Pass priority"),
            None,
        )
        if action is None:
            action = next(
                a for a in decision.actions if "Tap Plains for {W}" in a.description
            )
        submit_response(env, decision, action.reference)
    else:
        pytest.fail("Warp did not exile its permanent")

    assert obs.turn.turn_number == first_turn
    rows = observation_arrays(ObservationSpace(), obs)["agent_cards"]
    assert rows[:, column("agent_cards", "permission_not_yet")].sum() == 1
    for viewer in (caster, 1 - caster):
        view = decision_surface_view(env, viewer)
        side = "agent" if viewer == caster else "opponent"
        (exiled,) = [c for c in view[side]["exile"] if c.get("cast_permission")]
        assert exiled["cast_permission"]["after_turn"] == first_turn
    decision = capture_text_decision(env)
    assert f"cast for {{9}}, only after turn {first_turn}" in decision.text
    assert not any(
        a.description.startswith("Cast ") and "Bygone Colossus" in a.description
        for a in decision.actions
    )


@pytest.mark.parametrize(
    "scanship, sylvan",
    [(True, False), (True, True), (False, False)],
    ids=["scanship", "scanship-sylvan-library", "tannuk"],
)
def test_eoe_hand_offers_are_private_to_the_chooser(
    scanship: bool, sylvan: bool
) -> None:
    from managym.academy.trace import academy_actions
    from managym.experience_projection import definition_names
    from tests.fixtures.scene_nodes import hand_counts, offer_edges, printing

    played = "Uthros Scanship" if scanship else "Tannuk, Steadfast Second"
    secret = "Hill Giant"
    land = "Island" if scanship else "Mountain"
    lands = 4 if scanship else 3
    env = managym.Env(seed=23, skip_trivial=False)
    deck = {"Gray Ogre": 40, played: 1, secret: 1, land: lands}
    if sylvan:
        deck["Sylvan Library"] = 1
    actor = reset_to_first_main(
        env,
        managym.GameSetup(
            [
                managym.PlayerConfig("a", deck),
                managym.PlayerConfig("b", {"Plains": 40}),
            ],
            decklists="closed",
        ),
    )
    assert actor == 0
    other = 1 - actor
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, secret)
    for _ in range(lands):
        env.scenario_force_battlefield(actor, land, ready=True)
    if scanship:
        env.scenario_force_card_in_hand(actor, played)
    else:
        env.scenario_force_battlefield(actor, played, ready=True)
    if sylvan:
        env.scenario_force_battlefield(actor, "Sylvan Library", ready=True)
    env.scenario_refresh()

    if scanship:
        _choose(env, "Uthros Scanship")
        for _ in range(12):
            decision = capture_text_decision(env)
            if any("Select " in a.description for a in decision.actions):
                break
            action = next(
                (a for a in decision.actions if a.description == "Pass priority"),
                None,
            )
            if action is None:
                action = next(
                    (a for a in decision.actions if a.description.startswith("Tap ")),
                    None,
                )
            assert action is not None, decision.actions
            submit_response(env, decision, action.reference)
        else:
            pytest.fail("Scanship did not reach its discard")
        wording = "Select "
    else:
        wording = "with warp for {2}{R}"

    assert env.current_agent_index() == actor
    own, opposing = (env.observation_for_player(seat) for seat in (actor, other))
    decision = capture_text_decision(env)
    scene = _scene(env)
    scene_offers = offer_edges(scene)
    offers = academy_actions(own, actor)
    private = [
        offer
        for offer, action in zip(offers, decision.actions, strict=True)
        if wording in action.description
    ]
    expected = (secret, "Gray Ogre") if scanship else (secret,)
    if sylvan:
        # A drawn Ogre is now unlike the held one, so each is offered (CR 121.1).
        expected = (*expected, "Gray Ogre")
    assert len(private) == len(expected)
    names = definition_names(env)
    assert {
        printing(names, scene, scene_offers[offer["index"]].target) for offer in private
    } == set(expected)
    assert all(offer["focus"] for offer in private)
    assert not academy_actions(opposing, actor)
    assert secret in decision.text
    assert not opposing.action_space.actions
    assert not any(
        card.zone == managym.ZoneEnum.HAND for card in opposing.opponent_cards
    )
    assert secret not in env.semantic_observation_json(other)
    with pytest.raises(managym.AgentError, match="no active decision"):
        env.capture_decision(other, 0)

    own_board = decision_surface_view(env, actor)
    other_board = decision_surface_view(env, other)
    assert secret in own_board["definition_names"].values()
    assert not other_board["opponent"]["hand"]
    assert secret not in other_board["definition_names"].values()
    assert "Waiting for Seat" in other_board["decision_context"]["instruction"]
    assert secret not in json.dumps(other_board["decision_context"])
    known_before = [env.known_decklist(seat).known_main for seat in (actor, other)]
    assert secret not in known_before[1]
    if scanship:
        for discarded in set(expected):
            branch = env.clone_env()
            offered = capture_text_decision(branch)
            pick = next(a for a in offered.actions if discarded in a.description)
            submit_response(branch, offered, pick.reference)
            for seat, side in ((actor, "agent"), (other, "opponent")):
                board = decision_surface_view(branch, seat)
                assert discarded in {card["name"] for card in board[side]["graveyard"]}
            assert branch.known_decklist(actor).known_main == known_before[0]
            assert branch.known_decklist(other).known_main == {
                **known_before[1],
                discarded: 1,
            }
            _choose(branch, "Pass priority")
            assert branch.current_agent_index() == other
            assert hand_counts(branch, _scene(branch)) == {None: 2}
    else:
        # Scene is chooser-only. Pass without revealing the hand to inspect
        # the other seat's first eligible Scene at the same priority window.
        _choose(env, "Pass priority")
        assert env.current_agent_index() == other
        assert hand_counts(env, _scene(env)) == {None: 1}
        assert secret not in capture_text_decision(env).text


def test_pending_station_amount_reaches_policy_text_and_academy() -> None:
    env = priority_root((), ("Lumen-Class Frigate", "Hill Giant", "Gray Ogre"))
    _choose(env, "Activate ability")
    _choose(env, "Tap Hill Giant to station")
    views = [env.observation_for_player(viewer) for viewer in (0, 1)]
    batch = managym.encode_observation_batch(views, ObservationSpace().layout)
    _, _, data = batch.tables()["stack"]
    stack = np.frombuffer(data, batch_layout(batch.layout).records["stack"].dtype)
    np.testing.assert_allclose(stack["paid_amount"], [0.3, 0.3])
    for viewer, obs in enumerate(views):
        (ability,) = obs.stack_objects
        assert ability.paid_amount == 3
        (entry,) = decision_surface_view(env, viewer)["stack_objects"]
        assert "paid its cost: 3" in entry["label"]
    assert "paid its cost: 3" in capture_text_decision(env, history_capacity=0).text


def test_station_charge_loss_removes_colored_funding_from_live_offers() -> None:
    env = priority_root(
        ("Serra Angel",), ("The Eternity Elevator",), mana_floats="usable"
    )
    viewer = env.current_agent_index()
    (elevator,) = env.decision_observation().agent_permanents
    for charge in (19, 20, 19):
        env.edit_game_state(
            [managym.GameStateEdit.set_counters(elevator.id, "charge", charge)]
        )
        funded = charge == 20
        obs = env.decision_observation()
        (permanent,) = obs.agent_permanents
        assert permanent.counters["charge"] == charge
        assert (
            any(
                a["description"].startswith("Cast Serra Angel")
                for a in describe_actions(obs)
            )
            == funded
        )
        text = capture_text_decision(env)
        assert any("Cast " in a.description for a in text.actions) == funded
        assert any("for 20 mana" in a.description for a in text.actions) == funded
        board = decision_surface_view(env, viewer)
        (projected,) = board["agent"]["battlefield"]
        assert projected["counters"]["charge"] == charge
        cast = (
            TOKEN_KINDS["variant"],
            managym.catalog_token_value("Action::CastSpell"),
        )
        assert (
            any(
                edge.offered is not None and cast in edge.literal
                for edge in _scene(env).edges
            )
            == funded
        )


def test_bakersbane_duo_spell_spend_is_public_to_both_viewers() -> None:
    env = priority_root(("Serra Angel",), ("Bakersbane Duo",) + ("Plains",) * 5)
    payer = env.current_agent_index()
    for viewer, action in [(payer, "Cast"), (1 - payer, "Pass priority")]:
        _choose(env, action)
        assert env.current_agent_index() == viewer
        obs = env.observation_for_player(viewer)
        caster = obs.agent if viewer == payer else obs.opponent
        assert caster.turn_history.mana_spent_casting == 5
        turn_state = observation_arrays(ObservationSpace(), obs)["player_turn_state"]
        assert (
            turn_state[
                int(viewer != payer), column("player_turn_state", "mana_spent_casting")
            ]
            == 5
        )
        assert "spent 5 mana casting spells" in capture_text_decision(env).text


def test_previous_turn_reaches_policy_text_and_academy() -> None:
    env = priority_root(("Gray Ogre",), ("Mountain",) * 3)
    caster = env.current_agent_index()
    turn = env.observation_for_player(caster).turn.turn_number
    _choose(env, "Cast")
    for _ in range(24):
        if env.observation_for_player(caster).turn.turn_number > turn:
            break
        _choose(env, "Pass priority")
    else:
        pytest.fail("Next turn did not start")

    space = ObservationSpace()
    cast_column = column("player_turn_state", "spells_cast_last_turn")
    active_column = column("player_turn_state", "was_active_last_turn")
    for viewer in (0, 1):
        obs = env.observation_for_player(viewer)
        rows = observation_arrays(space, obs)["player_turn_state"]
        previous = int(viewer != caster)
        assert rows[previous, cast_column] == 1
        assert rows[previous, active_column] == 1
        assert rows[1 - previous, active_column] == 0
        side = "agent" if viewer == caster else "opponent"
        view = decision_surface_view(env, viewer)
        assert view[side]["spells_cast_last_turn"] == 1
        assert view["turn"]["last_turn_player_id"] == view[side]["id"]
    text = capture_text_decision(env).text
    assert "Previous turn's active player: Opponent." in text
    assert "Last turn: cast 1 spell." in text


def test_second_draw_triggers_share_public_history_in_text_and_policy_input() -> None:
    listeners = ("Erudite Wizard", "Homunculus Horde", "Mischievous Mystic")
    env = priority_root(("Lunar Insight",), listeners + ("Island",) * 3)
    drawer = env.current_agent_index()
    _choose(env, "Cast")
    for action in (
        "Pass priority",
        "Pass priority",
        "Erudite Wizard",
        "Homunculus Horde",
    ):
        _choose(env, action)

    space = ObservationSpace()
    for viewer, side in ((drawer, "agent_player"), (1 - drawer, "opponent_player")):
        assert env.current_agent_index() == viewer
        obs = env.observation_for_player(viewer)
        player = obs.agent if viewer == drawer else obs.opponent
        assert player.turn_history.cards_drawn == 3
        assert "drew 3 cards" in capture_text_decision(env).text
        row = observation_arrays(space, obs)[side]
        assert row[..., column(side, "cards_drawn")].item() == pytest.approx(0.3)
        if viewer == drawer:
            _choose(env, "Pass priority")


def test_attack_batch_both_choosers_see_gain_amount_and_occurrences() -> None:
    env = priority_root(
        ("Koala-Sheep",),
        ("Ancestor Dragon", "Gray Ogre", "Midnight Snack") + ("Plains",) * 3,
    )
    caster = env.current_agent_index()
    _choose(env, "Cast")
    viewers: set[int] = set()
    for _ in range(32):
        viewer = env.current_agent_index()
        assert viewer is not None
        observation = env.observation_for_player(viewer)
        player = observation.agent if caster == viewer else observation.opponent
        decision = capture_text_decision(env)
        if player.turn_history.life_gained == 5:
            assert player.turn_history.life_gains == 2
            assert "gained 5 life" in decision.text
            assert "gained life 2 times" in decision.text
            viewers.add(viewer)
            if len(viewers) == 2:
                return
        action = next(
            action
            for action in decision.actions
            if action.description.startswith("Attack with")
            or action.description == "Pass priority"
        )
        submit_response(env, decision, action.reference)
    pytest.fail(f"turn gain total reached viewers {viewers}")


def test_arahbo_and_hunter_replay_both_trigger_commands_with_a_private_draw() -> None:
    arahbo = "Arahbo, the First Fang"
    hunter = "Helpful Hunter"
    env = managym.Env(seed=23)
    raw, _ = env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig(
                    "a",
                    {
                        "Plains": 7,
                        "Scout's Warning": 1,
                        "Gray Ogre": 8,
                        hunter: 1,
                        arahbo: 1,
                    },
                ),
                managym.PlayerConfig("b", {"Mountain": 20}),
            ],
            decklists="closed",
            mana_payment=("auto", "auto"),
        )
    )
    keep_opening_hands(env, raw)
    env.scenario_clear_hand(0)
    for _ in range(6):
        env.scenario_force_battlefield(0, "Plains", ready=True)
    for name in (hunter, arahbo, "Plains", "Scout's Warning"):
        env.scenario_force_card_in_hand(0, name)
    env.scenario_refresh()
    _choose(env, arahbo)
    # Keeping an instant available exposes priority between trigger resolutions.
    _choose(env, "Pass priority")
    _choose(env, "Pass priority")
    _choose(env, hunter)
    _choose(env, "Pass priority")
    decision = capture_text_decision(env)
    _assert_policy_input_holds_the_decision(env, decision)
    assert len(decision.actions) == 2
    for source, top in ((arahbo, hunter), (hunter, arahbo)):
        [action] = [a for a in decision.actions if f"({source})" in a.description]
        branch = _replay_text_choice(env, action.reference)
        stack, _ = _stack_and_continuation(branch)
        assert f"({top})" in stack
        _choose(branch, "Pass priority")
        stack, _ = _stack_and_continuation(branch)
        assert f"({source})" in stack
        _choose(branch, "Pass priority")
        assert [
            card.characteristics.name
            for card in branch.observation_for_player(0).agent_cards
            if card.zone == managym.ZoneEnum.HAND
        ].count("Gray Ogre") == 1
        assert "Gray Ogre" not in branch.semantic_observation_json(1)
        opponent = decision_surface_view(branch, 1)
        assert not opponent["opponent"]["hand"]
        assert "Gray Ogre" not in opponent["definition_names"].values()


def test_entry_choice_replays_through_text_and_academy() -> None:
    env = priority_root(("Uncharted Haven",), ("Forest",))
    opening = capture_text_decision(env)
    play = next(
        a
        for a in opening.actions
        if "Play" in a.description and "Haven" in a.description
    )
    submit_response(env, opening, play.reference)
    decision = capture_text_decision(env)
    assert len(decision.actions) == 5
    _assert_policy_input_holds_the_decision(env, decision)
    blue = next(a for a in decision.actions if "Choose Blue" in a.description)
    branch = _replay_text_choice(env, blue.reference)
    assert "chosen color Blue" in capture_text_decision(branch).text
    for viewer in (0, 1):
        board = decision_surface_view(branch, viewer)
        lands = board["agent"]["battlefield"] + board["opponent"]["battlefield"]
        haven = next(p for p in lands if p["name"] == "Uncharted Haven")
        assert haven["chosen"] == "color Blue"
        assert haven["tapped"]


def test_curator_pile_handoff_survives_viewer_reconnect_and_command_replay(
    tmp_path: Path,
) -> None:
    names = ("Gray Ogre", "Hill Giant", "Forest", "Plains", "Swamp")
    env = _inspection_position(names, ("Curator of Destinies",), 6)
    _choose(env, "Cast ")
    for i, name in enumerate(names):
        decision = capture_text_decision(env)
        assert len(decision.actions) == 2
        assert all(name in action.description for action in decision.actions)
        assert not decision_surface_view(env, 1)["agent"].get("inspected")
        _assert_policy_input_holds_the_decision(env, decision)
        _choose(env, "face-up pile" if i % 2 == 0 else "face-down pile")

    face_up = set(names[::2])
    face_down = set(names[1::2])
    assert env.current_agent_index() == 1
    for fork in (env, env.clone_env()):
        decision = capture_text_decision(fork)
        _assert_policy_input_holds_the_decision(fork, decision)
        assert {
            card["name"]
            for card in decision_surface_view(fork, 1)["agent"]["inspected"]
        } == face_up
        for name in face_down:
            assert name not in decision.text
            assert name not in json.dumps(decision_surface_view(fork, 1))
        session = GameSession(trace_dir=tmp_path)
        session.human_seat = 1
        session.env = fork
        session.obs = fork.observation_for_player(1)
        recovered = session.current_recovery("reconnect")
        labels = [offer["label"] for offer in recovered["frame"]["offers"]]
        assert len(labels) == 2 and all(name in labels[0] for name in face_up)
        assert "face-down pile (2 cards)" in labels[1]
        assert all(name not in json.dumps(recovered) for name in face_down)
        choice = next(
            a for a in decision.actions if "face-down pile (2 cards)" in a.description
        )
        branch = _replay_text_choice(fork, choice.reference)
        opponent = decision_surface_view(branch, 1)
        assert {c["name"] for c in opponent["opponent"]["graveyard"]} >= face_up
        assert not branch.observation_for_player(1).opponent.known_hand
        assert not opponent["opponent"].get("known_hand")
        for name in face_down:
            assert name not in json.dumps(opponent)


def test_biogenic_shares_are_announced_in_text_and_visible_on_both_tables() -> None:
    env = priority_root(
        ("Biogenic Upgrade",),
        ("Forest",) * 6 + ("Gray Ogre",),
        opponent=("Hill Giant",),
    )
    _choose(env, "Cast ")
    _choose(env, "(Gray Ogre)")
    _choose(env, "(Hill Giant)")
    decision = capture_text_decision(env)
    assert "Stage: divide. Assign this target's share" in decision.text
    assert len(decision.actions) == 2
    observation = _assert_policy_input_holds_the_decision(env, decision)
    assert {action.division_amount for action in observation.action_space.actions} == {
        1,
        2,
    }
    [announcement] = [
        frame for frame in observation.continuation if frame.division_remaining
    ]
    assert announcement.division_remaining == 3
    share = next(
        a for a in decision.actions if "Assign 2 to Gray Ogre" in a.description
    )
    branch = _replay_text_choice(env.snapshot().restore(), share.reference)
    if not branch.observation_for_player(0).stack_objects:
        payment = decision_surface_view(branch, 0)["decision_context"]
        assert payment["stage"] == "payment"
        assert any("1 assigned to Hill Giant" in fact for fact in payment["pending"])
        _choose(branch, "Pay the offered cost")
    for viewer in (0, 1):
        [spell] = decision_surface_view(branch, viewer)["stack_objects"]
        assert "2 assigned to Gray Ogre" in spell["label"]
        assert "1 assigned to Hill Giant" in spell["label"]


def test_retarget_and_each_player_chooses_surface_in_text_and_academy() -> None:
    env = priority_root(
        ("Deadly Brew",),
        ("Swamp", "Forest", "Gray Ogre", "Hill Giant"),
        opponent=("Gray Ogre",),
    )
    _choose(env, "Cast ")
    while (
        decision_surface_view(env, 0)["decision_context"]["stage"]
        != "each_player_chooses"
    ):
        _choose(env, "Pass")
    decision = capture_text_decision(env)
    assert "Stage: each player chooses." in decision.text
    _assert_policy_input_holds_the_decision(env, decision)
    assert (
        decision_surface_view(env, 0)["decision_context"]["stage"]
        == "each_player_chooses"
    )


def test_restored_retarget_assignment_binds_viewer_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy_env = priority_root(
        ("Teach by Example", "Biogenic Upgrade"),
        ("Island", "Mountain")
        + ("Forest",) * 6
        + ("Gray Ogre", "Hill Giant", "Llanowar Elves", "Wind Drake"),
        opponent=("Wind Drake",),
    )
    _choose(copy_env, "(Teach by Example)")
    while not copy_env.is_game_over():
        actions = capture_text_decision(copy_env).actions
        if any("(Biogenic Upgrade)" in a.description for a in actions):
            break
        _choose(copy_env, "Pass")
    _choose(copy_env, "(Biogenic Upgrade)")
    _choose(copy_env, "(Gray Ogre)")
    _choose(copy_env, "(Hill Giant)")
    _choose(copy_env, "(Llanowar Elves)")
    _choose(copy_env, "Pay the offered cost")
    while decision_surface_view(copy_env, 0)["decision_context"]["stage"] != "retarget":
        _choose(copy_env, "Pass")

    def target_ref(display_id: int) -> dict[str, object]:
        return {"kind": "object", "id": {"entity": display_id, "incarnation": 0}}

    # Replay admission binds the native catalog. Supply the fixture's
    # definition IDs by key so this tests the retained projection across
    # catalog growth without changing the recorded digest.
    retained_ids = {
        "rna.biogenic_upgrade": 126,
        "lea.forest": 471,
        "lea.gray_ogre": 535,
        "lea.hill_giant": 577,
        "lea.island": 631,
        "lea.llanowar_elves": 708,
        "lea.mountain": 786,
        "stx.teach_by_example": 1090,
        "por.wind_drake": 1285,
    }
    definition_ids = {
        row["card_def_id"]: retained_ids[row["key"]]
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
        if row["key"] in retained_ids
    }

    def retained_observation(obs: managym.Observation) -> dict[str, Any]:
        projection = serialize_observation(obs)
        for seat in ("agent", "opponent"):
            player = projection[seat]
            for field in ("main_counts", "unseen_counts"):
                player[field] = {
                    str(definition_ids[int(key)]): count
                    for key, count in player[field].items()
                }
            for zone in ("graveyard", "stack"):
                for card in player[zone]:
                    card["registry_key"] = definition_ids[card["registry_key"]]
        return projection

    current_hashes: set[str] = set()
    native_digests: set[str] = set()
    for order, text_order in (
        ([373, 374], "P12 (Wind Drake), P13 (Wind Drake)"),
        ([374, 373], "P13 (Wind Drake), P12 (Wind Drake)"),
    ):
        branch = copy_env.snapshot().restore()
        for display_id in order:
            subjects = json.loads(branch.decision_offer_subjects_json(0))
            [index] = [
                i
                for i, choices in enumerate(subjects)
                if choices and choices[0]["object"]["subject"] == target_ref(display_id)
            ]
            offer = capture_text_decision(branch)
            submit_response(branch, offer, offer.actions[index].reference)
        branch = branch.snapshot().restore()
        native_digests.add(branch.state_digest())
        decision = capture_text_decision(branch)
        assert render_decision(decision.capture_json).text == decision.text
        assert f"New targets chosen so far: {text_order}." in decision.text
        assert "Choose target 3 for a copy of Biogenic Upgrade" in decision.text
        assert "Keep P11 (Llanowar Elves)" in decision.text
        assert "1 assigned to Llanowar Elves" in decision.text
        _assert_policy_input_holds_the_decision(branch, decision)

        context = decision_surface_view(branch, 0)["decision_context"]
        retarget = context["retarget"]
        assert [target["subject"] for target in retarget["chosen"]] == [
            target_ref(display_id) for display_id in order
        ]
        assert retarget["keep"]["target"]["subject"] == target_ref(372)
        assert "retarget" not in decision_surface_view(branch, 1)["decision_context"]

        obs = branch.observation_for_player(0)
        ability, original = obs.stack_objects
        assert ability.kind == managym.StackObjectKindEnum.TRIGGERED_ABILITY
        assert obs.action_space.focus == [ability.stack_object_id]
        assert retarget["subject"] == {
            "kind": "copy",
            "label": "Biogenic Upgrade",
            "original": original.stack_object_id,
        }
        academy = GameSession(trace_dir=tmp_path)
        academy.human_seat = 0
        academy.env = branch
        academy.obs = obs
        recovery = academy.current_recovery("reconnect")
        assert (
            recovery["frame"]["projection"]["decision_context"]["retarget"] == retarget
        )

        current = recorded_viewer_frame(
            {
                "match_id": "biogenic-upgrade",
                "viewer_frame_version": VIEWER_FRAME_VERSION,
            },
            obs,
            branch,
            revision=2,
        )
        assert current["projection"]["decision_context"]["retarget"] == retarget
        current_hashes.add(current["frame_hash"])
        with monkeypatch.context() as patch:
            patch.setattr(
                "manabot.sim.frames.serialize_observation", retained_observation
            )
            retained = recorded_viewer_frame(
                {
                    "match_id": "biogenic-upgrade",
                    "viewer_frame_version": "native-decision-context-v1",
                },
                obs,
                branch,
                revision=2,
            )
        assert "retarget" not in retained["projection"]["decision_context"]
        assert retained["frame_hash"] == (
            "eb558b8d3455da8204b5a1b3824ce5ea194e106565909a60fd0ea485ac1424b9"
        )

        _choose(branch, "Keep P11 (Llanowar Elves)")
        published = branch.observation_for_player(0)
        copy, original = published.stack_objects
        assert copy.is_copy
        assert [target.permanent_id for target in copy.targets] == [*order, 372]
        assert [target.permanent_id for target in original.targets] == [370, 371, 372]
        for _ in range(2):
            _choose(branch, "Pass priority")
        resolved = branch.observation_for_player(0)
        [remaining] = resolved.stack_objects
        assert remaining.stack_object_id == original.stack_object_id
        assert {
            target.id: target.plus1_counters
            for target in resolved.agent_permanents + resolved.opponent_permanents
            if target.plus1_counters
        } == {target_id: 2 for target_id in [*order, 372]}
    assert len(native_digests) == len(current_hashes) == 2


def _pass_until_retarget(env: managym.Env, viewer: int) -> None:
    for _ in range(8):
        context = json.loads(env.decision_context_json(viewer))
        if context["stage"] == "retarget":
            return
        _choose(env, "Pass priority")
    raise AssertionError("Retarget decision was not offered")


def _packed_retarget_reference(
    space: ObservationSpace, observation: managym.Observation, object_id: int
) -> int:
    [(frame_index, references)] = [
        (index, frame.effect_execution_references)
        for index, frame in enumerate(observation.continuation, 1)
        if frame.kind == 6 and frame.decision == 21
    ]
    [ordinal] = [
        index
        for index, reference in enumerate(references, 1)
        if reference.object == object_id
    ]
    rows = observation_arrays(space, observation)["relations"]
    [row] = rows[
        (rows[:, column("relations", "kind")] == 10)
        & (rows[:, column("relations", "frame")] == frame_index)
        & (rows[:, column("relations", "ordinal")] == ordinal)
    ]
    return int(row[column("relations", "reference")])


def test_retarget_ability_keeps_its_stack_row_and_bound_command(tmp_path: Path) -> None:
    root = priority_root(
        ("Bolt Bend",),
        ("Weaponize the Monsters", "Gray Ogre", "Hill Giant") + ("Mountain",) * 8,
    )
    for sacrifice in ("Gray Ogre", "Hill Giant"):
        _choose(root, "Activate ability of")
        _choose(root, "Target Opponent")
        _choose(root, f"Sacrifice {sacrifice}")
    _choose(root, "(Bolt Bend)")

    def session(env: managym.Env) -> GameSession:
        academy = GameSession(trace_dir=tmp_path)
        deck = dict.fromkeys(
            (
                "Bolt Bend",
                "Weaponize the Monsters",
                "Gray Ogre",
                "Hill Giant",
                "Mountain",
            ),
            20,
        )
        config = GameConfig(deck, deck, "passive", seed=23, auto_pass=False)
        academy.record_players = AttemptStore.players_for_game(config.to_record())
        academy._begin(
            config,
            env,
            env.observation_for_player(0),
            passive_policy,
            match_id=academy.match_id,
            timestamp="2026-12-02T00:00:00+00:00",
            played_from=None,
        )
        return academy

    initial = session(root)
    choice = initial.current_recovery("reconnect")["frame"]
    initial_observation = root.observation_for_player(0)
    spell, *abilities = initial_observation.stack_objects
    assert (
        spell.characteristics is not None and spell.characteristics.name == "Bolt Bend"
    )
    assert not spell.targets
    assert len(abilities) == 2
    assert abilities[0].source_permanent_id == abilities[1].source_permanent_id
    arena = recorded_viewer_frame(
        {
            "match_id": "same-source-abilities",
            "viewer_frame_version": VIEWER_FRAME_VERSION,
        },
        initial_observation,
        root,
        revision=1,
    )
    for frame in (choice, arena):
        assert {
            (offer["subjects"][0]["object"]["subject"]["id"], offer["label"])
            for offer in frame["offers"]
        } == {
            (
                entry.stack_object_id,
                f"Target Ability of Weaponize the Monsters · #{entry.stack_object_id}",
            )
            for entry in abilities
        }

    space = ObservationSpace()
    stack_start = 2 + 2 * (
        space.config.max_cards_per_player + space.config.max_permanents_per_player
    )
    for index, entry in enumerate(abilities):
        branch = root.snapshot().restore()
        _choose(branch, f"Target S{index + 2}")
        _pass_until_retarget(branch, 0)
        restored = branch.snapshot().restore()
        academy = session(restored)
        academy.revision = 1
        frame = academy.current_recovery("reconnect")["frame"]
        exact = {"kind": "stack", "id": entry.stack_object_id}
        context = frame["projection"]["decision_context"]
        assert context["retarget"]["subject"] == exact | {
            "label": "Ability of Weaponize the Monsters"
        }
        assert context["targets"][0]["object"]["subject"] == exact
        assert "retarget" not in decision_surface_view(restored, 1)["decision_context"]
        decision = capture_text_decision(restored)
        assert f"Choose target 1 for S{index + 2}" in decision.text
        assert render_decision(decision.capture_json).text == decision.text
        obs = restored.observation_for_player(0)
        assert obs.stack_objects[1 + index].stack_object_id == entry.stack_object_id
        assert obs.continuation[1 + index].source.object == entry.source_permanent_id
        assert _packed_retarget_reference(space, obs, entry.stack_object_id) == (
            stack_start + index + 2
        )

        [offer] = frame["offers"]
        command = command_for_offer(frame, offer)
        before = restored.state_digest()
        for invalid, rejection in (
            ({"expected_revision": 0}, "stale_revision"),
            ({"offer_id": offer["id"] + 1}, "unknown_offer"),
        ):
            refused = academy.hero_command(
                command | invalid | {"command_id": rejection}
            )
            assert refused["rejection"]["code"] == rejection
            assert restored.state_digest() == before
        assert academy.hero_command(command)["status"] == "accepted"
        targets = {
            ability.stack_object_id: ability.targets[0].player_id
            for ability in restored.observation_for_player(0).stack_objects
        }
        assert targets == {
            entry.stack_object_id: obs.agent.id,
            abilities[1 - index].stack_object_id: obs.opponent.id,
        }


def test_retarget_keep_binds_same_name_permanents(tmp_path: Path) -> None:
    root = priority_root(
        ("Teach by Example", "Lightning Bolt"),
        ("Island", "Mountain", "Mountain", "Wind Drake"),
        opponent=("Wind Drake",),
    )
    _choose(root, "(Teach by Example)")
    _choose(root, "Pay the offered cost")
    for _ in range(2):
        _choose(root, "Pass priority")
    _choose(root, "(Lightning Bolt)")

    space = ObservationSpace()
    permanent_start = 2 + 2 * space.config.max_cards_per_player
    packed_targets: set[int] = set()
    for alias, display_id, seat in (("P4", 205, 0), ("P5", 206, 1)):
        branch = root.snapshot().restore()
        _choose(branch, f"Target {alias} (Wind Drake)")
        _pass_until_retarget(branch, 0)
        branch = branch.snapshot().restore()
        obs = branch.observation_for_player(0)
        academy = GameSession(trace_dir=tmp_path)
        academy.env = branch
        academy.obs = obs
        frame = academy.current_recovery("reconnect")["frame"]
        [keep] = [
            offer
            for offer in frame["offers"]
            if offer["action_type"] == "DECLINE_CHOICE"
        ]
        target = frame["projection"]["decision_context"]["retarget"]["keep"]["target"]
        assert keep["label"] == f"Keep Wind Drake · #{display_id}"
        assert keep["subjects"] == [{"role": "target", "object": target}]
        assert target["subject"] == {
            "kind": "object",
            "id": {"entity": display_id, "incarnation": 0},
        }
        permanents = obs.agent_permanents if seat == 0 else obs.opponent_permanents
        [index] = [
            i for i, permanent in enumerate(permanents) if permanent.id == display_id
        ]
        packed = _packed_retarget_reference(space, obs, display_id)
        assert (
            packed
            == permanent_start
            + seat * space.config.max_permanents_per_player
            + index
            + 1
        )
        packed_targets.add(packed)
        _choose(branch, f"Keep {alias} (Wind Drake)")
        copy = branch.observation_for_player(0).stack_objects[0]
        assert copy.is_copy and copy.targets[0].permanent_id == display_id
    assert len(packed_targets) == 2


def test_retarget_keep_binds_same_name_stack_entries(tmp_path: Path) -> None:
    root = priority_root(
        ("Lightning Bolt", "Lightning Bolt", "Teach by Example", "Counterspell"),
        ("Mountain",) * 2 + ("Island",) * 4,
    )
    for player in ("You", "Opponent"):
        decision = capture_text_decision(root)
        bolt = next(
            action
            for action in decision.actions
            if action.description.startswith("Cast ")
            and "(Lightning Bolt)" in action.description
        )
        submit_response(root, decision, bolt.reference)
        _choose(root, f"Target {player}")
    _choose(root, "(Teach by Example)")
    for _ in range(2):
        _choose(root, "Pass priority")
    _choose(root, "(Counterspell)")

    counter, *bolts = root.observation_for_player(0).stack_objects
    assert (
        counter.characteristics is not None
        and counter.characteristics.name == "Counterspell"
    )
    assert not counter.targets
    assert len(bolts) == 2
    for keep_at, bolt in enumerate(bolts):
        other = bolts[1 - keep_at]
        branch = root.snapshot().restore()
        _choose(branch, f"Target S{keep_at + 2} (Lightning Bolt)")
        _pass_until_retarget(branch, 0)
        branch = branch.snapshot().restore()
        observation = branch.observation_for_player(0)
        retarget = decision_surface_view(branch, 0)["decision_context"]["retarget"]
        trigger, counter, *stacked_bolts = observation.stack_objects
        assert trigger.kind == managym.StackObjectKindEnum.TRIGGERED_ABILITY
        assert counter.characteristics is not None
        assert counter.characteristics.name == "Counterspell"
        assert [entry.stack_object_id for entry in stacked_bolts] == [
            entry.stack_object_id for entry in bolts
        ]
        assert retarget["subject"] == {
            "kind": "copy",
            "label": "Counterspell",
            "original": counter.stack_object_id,
        }
        assert retarget["keep"]["target"]["subject"] == {
            "kind": "stack",
            "id": bolt.stack_object_id,
        }
        assert "retarget" not in decision_surface_view(branch, 1)["decision_context"]

        text = capture_text_decision(branch)
        assert "Choose target 1 for a copy of Counterspell" in text.text
        keep_text = f"Keep S{keep_at + 3} (Lightning Bolt)"
        assert keep_text in text.text

        academy = GameSession(trace_dir=tmp_path)
        academy.env = branch
        academy.obs = observation
        academy.human_seat = 0
        recovery = academy.current_recovery("reconnect")["frame"]
        arena = recorded_viewer_frame(
            {
                "match_id": "same-name-bolts",
                "viewer_frame_version": VIEWER_FRAME_VERSION,
            },
            observation,
            branch,
            revision=2,
        )
        for frame in (recovery, arena):
            projection = frame["projection"]
            assert projection["decision_context"]["retarget"] == retarget
            assert {bolt.stack_object_id, other.stack_object_id} <= {
                entry["id"] for entry in projection["stack_objects"]
            }
            [keep] = [
                offer
                for offer in frame["offers"]
                if offer["label"] == f"Keep Lightning Bolt · #{bolt.stack_object_id}"
            ]
            assert keep["subjects"] == [
                {"role": "target", "object": retarget["keep"]["target"]}
            ]
            [change] = [
                offer
                for offer in frame["offers"]
                if offer["label"] == f"Target Lightning Bolt · #{other.stack_object_id}"
            ]
            assert change["subjects"][0]["object"]["subject"] == {
                "kind": "stack",
                "id": other.stack_object_id,
            }

        _choose(branch, keep_text)
        copy = branch.observation_for_player(0).stack_objects[0]
        assert copy.is_copy
        assert copy.targets[0].stack_object_id == bolt.stack_object_id
        for _ in range(2):
            _choose(branch, "Pass priority")
        remaining = {
            item.stack_object_id
            for item in branch.observation_for_player(0).stack_objects
        }
        assert bolt.stack_object_id not in remaining
        assert other.stack_object_id in remaining


def test_retarget_copy_names_a_countered_original() -> None:
    env = priority_root(
        ("Teach by Example", "Lightning Bolt", "Counterspell"),
        ("Mountain", "Island", "Mountain", "Wind Drake"),
        opponent=("Island", "Island"),
    )
    env.scenario_clear_hand(1)
    env.scenario_force_card_in_hand(1, "Counterspell")
    env.scenario_refresh()
    _choose(env, "(Teach by Example)")
    _choose(env, "Pay the offered cost")
    for _ in range(2):
        _choose(env, "Pass priority")
    _choose(env, "(Lightning Bolt)")
    _choose(env, "Target Opponent")
    _choose(env, "Pass priority")
    _choose(env, "(Counterspell)")
    _choose(env, "(Lightning Bolt)")
    _pass_until_retarget(env, 0)
    env = env.snapshot().restore()

    assert decision_surface_view(env, 0)["decision_context"]["retarget"]["subject"] == {
        "kind": "copy",
        "label": "Lightning Bolt",
    }
    assert "retarget" not in decision_surface_view(env, 1)["decision_context"]
    assert (
        "Choose target 1 for a copy of Lightning Bolt."
        in capture_text_decision(env).text
    )
    assert not any(
        item.characteristics is not None
        and item.characteristics.name == "Lightning Bolt"
        for item in env.observation_for_player(0).stack_objects
    )
    _choose(env, "(Wind Drake)")
    [copy] = env.observation_for_player(0).stack_objects
    assert copy.is_copy and copy.characteristics.name == "Lightning Bolt"
    for _ in range(2):
        _choose(env, "Pass priority")
    assert all(
        permanent.characteristics.name != "Wind Drake"
        for permanent in env.observation_for_player(0).agent_permanents
    )


def test_savage_ventmaw_end_of_turn_mana_renders_in_text_and_academy() -> None:
    env = priority_root((), ("Savage Ventmaw",), opponent=())
    while (
        not env.is_game_over()
        and not env.observation_for_player(0).agent.pooled_mana_classes
    ):
        decision = capture_text_decision(env)
        action = next(
            (
                a
                for a in decision.actions
                if "Attack with Savage Ventmaw" in a.description
            ),
            next(
                (
                    a
                    for a in decision.actions
                    if "Pass" in a.description or "Decline" in a.description
                ),
                decision.actions[0],
            ),
        )
        submit_response(env, decision, action.reference)
    decision = capture_text_decision(env)
    assert "Of the mana above: R 3, G 3; expires at end of turn." in decision.text
    view = decision_surface_view(env, 0)
    assert view["agent"]["pooled_mana_classes"] == [
        {
            "mana": [0, 0, 0, 3, 3, 0],
            "combat": False,
            "expiry": "end_of_turn",
        }
    ]


def _pending_militant_discard() -> managym.Env:
    env = priority_root(
        ("Seize the Spoils", "Lightning Bolt"),
        ("Mountain",) * 3 + ("Dryad Militant",),
        opponent=("Dryad Militant",),
    )
    _choose(env, "Seize the Spoils")
    _choose(env, "Lightning Bolt")
    return env


def test_discard_payment_replays_both_militant_replacement_commands() -> None:
    env = _pending_militant_discard()
    decision = capture_text_decision(env)
    _assert_policy_input_holds_the_decision(env, decision)
    assert len(decision.actions) == 2
    for action in decision.actions:
        assert "Dryad Militant" in action.description
        assert "Exile instead" in action.description
        branch = _replay_text_choice(env, action.reference)
        cards = branch.observation_for_player(0).agent_cards
        assert any(
            card.characteristics.name == "Lightning Bolt"
            and card.zone == managym.ZoneEnum.EXILE
            for card in cards
        )


def test_discard_payment_refuses_opponent_sampling_and_keeps_caster_sampling() -> None:
    env = _pending_militant_discard()
    with pytest.raises(
        managym.AgentError,
        match="cannot sample while the opponent is casting or activating",
    ):
        env.clone_env().determinize(0, 1)
    with pytest.raises(
        managym.AgentError,
        match="cannot sample while the opponent is casting or activating",
    ):
        env.possible_world_space_json(1)
    sample = env.clone_env()
    sample.determinize(0, 0)
    decision = capture_text_decision(sample)
    assert len(decision.actions) == 2
    submit_response(sample, decision, decision.actions[0].reference)
    observation = sample.observation_for_player(0)
    [spell] = observation.stack_objects
    assert spell.characteristics is not None
    assert spell.characteristics.name == "Seize the Spoils"
    [exiled] = [
        card for card in observation.agent_cards if card.zone == managym.ZoneEnum.EXILE
    ]
    assert exiled.characteristics.name == "Lightning Bolt"


def test_banner_replays_the_type_group_and_leaf_before_entry() -> None:
    env = priority_root(("Banner of Kinship",), ("Forest",) * 5 + ("Taurean Mauler",))
    _choose(env, "Banner of Kinship")
    for _ in range(4):
        groups = capture_text_decision(env)
        if any("Types " in action.description for action in groups.actions):
            break
        _choose(env, "Pass priority")
    _assert_policy_input_holds_the_decision(env, groups)
    for action in groups.actions:
        leaf = _replay_text_choice(env, action.reference)
        names = capture_text_decision(leaf)
        _assert_policy_input_holds_the_decision(leaf, names)
        for name in names.actions:
            if name.description.split()[-1] == "Elf":
                resolved = _replay_text_choice(leaf, name.reference)
                for viewer in (0, 1):
                    assert (
                        '"chosen":{"CreatureType":"Elf"}'
                        in resolved.observation_for_player(viewer).toJSON()
                    )
                return
    pytest.fail("Elf was absent from the creature-type choices")


def test_tinybones_stashes_a_card_discarded_to_activate_landcycling() -> None:
    env = priority_root(
        ("Giant Koi",), ("Island", "Island"), opponent=("Tinybones, Bauble Burglar",)
    )
    _choose(env, "Giant Koi")
    for _ in range(8):
        cards = env.observation_for_player(0).agent_cards
        if any(
            card.characteristics.name == "Giant Koi"
            and card.zone == managym.ZoneEnum.EXILE
            for card in cards
        ):
            return
        _choose(env, "Pass priority")
    pytest.fail("Tinybones did not exile the discarded landcycler")


def test_angel_replaces_a_one_life_gain_and_updates_its_power_at_25() -> None:
    env = priority_root((), ("Vampire Neonate", "Angel of Vitality", "Swamp", "Swamp"))
    env.scenario_set_life(0, 24)
    env.scenario_refresh()
    _choose(env, "Vampire Neonate")
    for _ in range(4):
        obs = env.observation_for_player(0)
        if obs.agent.life == 26:
            assert obs.opponent.life == 19
            [angel] = [
                p.characteristics
                for p in obs.agent_permanents
                if p.characteristics.name == "Angel of Vitality"
            ]
            assert (angel.power, angel.toughness) == (4, 4)
            return
        _choose(env, "Pass priority")
    pytest.fail("Angel of Vitality did not replace the gain from 24 life")


def test_zenos_chosen_permanents_and_brynhildr_lore_grant_reach_llm_text() -> None:
    zenos_env = priority_root(
        ("Zenos yae Galvus",),
        ("Swamp",) * 5,
        opponent=("Gray Ogre", "Hill Giant"),
    )
    _choose(zenos_env, "Zenos yae Galvus")
    for _ in range(8):
        decision = capture_text_decision(zenos_env)
        if any("Hill Giant" in a.description for a in decision.actions):
            _choose(zenos_env, "Hill Giant")
        elif re.search(r"chose [A-Z]\d+", decision.text):
            break
        else:
            _choose(zenos_env, "Pass priority")
    else:
        pytest.fail("Zenos's chosen permanent did not reach LLM text")

    saga_env = priority_root(
        ("Summon: Brynhildr",),
        ("Mountain",) * 2,
    )
    _choose(saga_env, "Summon: Brynhildr")
    for _ in range(8):
        decision = capture_text_decision(saga_env)
        if "they put a lore counter on its source this turn" in decision.text:
            break
        _choose(saga_env, "Pass priority")
    else:
        pytest.fail("Brynhildr's put_lore_counter_on_source did not reach LLM text")


def test_riot_entry_text_projects_the_counters_already_chosen() -> None:
    env = priority_root(
        ("Gray Ogre",),
        (
            "Rhythm of the Wild",
            "Rhythm of the Wild",
            "Mountain",
            "Mountain",
            "Mountain",
        ),
    )
    _choose(env, "Cast ")
    while not any(
        "Native description: Riot:" in a.description
        for a in capture_text_decision(env).actions
    ):
        _choose(env, "Pass priority")
    first = capture_text_decision(env)
    assert "riot choices remaining: 2" in first.text
    [counter] = [a for a in first.actions if "Riot: +1/+1 counter" in a.description]
    submit_response(env, first, counter.reference)
    second = capture_text_decision(env)
    assert "riot choices remaining: 1" in second.text
    assert "entry counters: " in second.text
    assert any("Riot: haste" in a.description for a in second.actions)


def test_plague_of_vermin_bid_text_tracks_totals_and_passes() -> None:
    env = priority_root(("Plague of Vermin",), ("Swamp",) * 7)
    _choose(env, "Cast ")
    while not any(
        "Native description: Pay 2 life" in a.description
        for a in capture_text_decision(env).actions
    ):
        _choose(env, "Pass priority")
    opening = capture_text_decision(env)
    assert "life bid totals: [0, 0]" in opening.text
    assert "life bid passes: 0" in opening.text
    [pay] = [a for a in opening.actions if "Pay 2 life" in a.description]
    submit_response(env, opening, pay.reference)
    answered = capture_text_decision(env).text
    assert "life bid totals: [2, 0]" in answered
    assert "life bid passes: 0" in answered


def test_teferis_protection_reaches_text_as_the_casters_protection() -> None:
    env = priority_root(("Teferi's Protection",), ("Plains",) * 3)
    _choose(env, "Cast ")
    for _ in range(2):  # both players pass and the spell resolves
        priority = capture_text_decision(env)
        submit_response(env, priority, priority.actions[0].reference)
    # Both seats read the line, so it names the holder only under "affects".
    for holder in ("You", "Opponent"):
        text = capture_text_decision(env).text
        [effect] = [
            line
            for line in text.splitlines()
            if "protection from" in line and line.startswith("Effect ")
        ]
        assert (
            "until its controller's next turn: protection from everything (" in effect
        )
        assert effect.endswith(f"affects {holder} (record 2).")
        if holder == "You":
            decision = capture_text_decision(env)
            submit_response(env, decision, decision.actions[0].reference)


def test_absolute_virtue_static_protection_reaches_text_and_experience() -> None:
    env = priority_root((), ("Absolute Virtue",))
    controller = env.current_agent_index()
    for viewer in (controller, 1 - controller):
        projected = serialize_observation(env.observation_for_player(viewer))
        holder, other = (
            ("agent", "opponent") if viewer == controller else ("opponent", "agent")
        )
        [listed] = projected[holder]["effects"]
        assert listed["description"] == "You: protection from each opponent"
        assert listed["duration"] == "Indefinite"
        assert not projected[other].get("effects")
    # Both seats read the line, so it names the holder only under "affects",
    # and a static's effect carries no duration to print.
    for holder in ("You", "Opponent"):
        decision = capture_text_decision(env)
        [effect] = [
            line
            for line in decision.text.splitlines()
            if "protection from" in line and line.startswith("Effect ")
        ]
        assert re.match(r"Effect \S+ protection from each opponent \(", effect), effect
        assert effect.endswith(f"affects {holder} (record 1).")
        if holder == "You":
            submit_response(env, decision, decision.actions[0].reference)


def test_a_chosen_behold_type_is_public_on_the_stack() -> None:
    """Celestial Reunion's chosen type reaches text, Observation and Scene."""
    env = priority_root(
        ("Celestial Reunion",), ("Llanowar Elves", "Llanowar Elves", "Forest", "Forest")
    )
    caster = env.current_agent_index()
    _choose(env, "Cast")
    _choose(env, "X = 1")
    _choose(env, "Behold 2 creatures of a type you choose")
    _choose(env, "Choose Elf")
    _choose(env, "Behold Llanowar Elves")
    _choose(env, "Behold Llanowar Elves")
    _choose(env, "Pay the offered cost")
    for viewer in (caster, 1 - caster):
        observation = env.observation_for_player(viewer)
        assert [item.chosen_creature_type for item in observation.stack_objects] == [
            "Elf"
        ]
    stack, _ = _stack_and_continuation(env)
    assert stack.startswith("S1") and "chosen Elf" in stack
    assert _scene(env)


def _choose_until(env: managym.Env, done: str, *wordings: str) -> None:
    """Advance by the first offer matching `wordings` until `done` is offered."""
    for _ in range(24):
        actions = capture_text_decision(env).actions
        if any(done in action.description for action in actions):
            return
        wording = next(w for w in wordings if any(w in a.description for a in actions))
        _choose(env, wording)
    raise AssertionError(f"{done} never offered")


def test_cards_revealed_from_the_opponents_hand_reach_their_chooser() -> None:
    env = priority_root(("Taster of Wares",), ("Swamp",) * 3)
    chooser = env.current_agent_index()
    env.scenario_clear_hand(1 - chooser)
    for card in ("Taster of Wares", "Swamp"):
        env.scenario_force_card_in_hand(1 - chooser, card)
    env.scenario_refresh()
    _choose(env, "(Taster of Wares)")
    _choose_until(env, "Target Opponent", "Pass priority", "Pay the")
    _choose(env, "Target Opponent")
    _choose_until(env, "Select ", "Pass priority")
    _choose(env, "(Swamp)")  # The opponent reveals one card.
    assert env.current_agent_index() == chooser
    [offer] = capture_text_decision(env).actions
    assert "(Swamp)" in offer.description
    assert len(env.decision_observation().opponent_cards) == 1


def test_an_effect_on_a_spell_names_its_stack_entry() -> None:
    env = priority_root(
        ("Lightning Strike",), ("Mountain", "Mountain", "Goliath Daydreamer")
    )
    _choose(env, "(Lightning Strike)")
    _choose_until(env, "Pass priority", "Target Opponent", "Pay the")
    _choose(env, "Pass priority")
    _choose(env, "Pass priority")  # Daydreamer's cast trigger resolves.
    text = capture_text_decision(env).text
    assert "dream counter" in text


@pytest.mark.parametrize(
    "name, pip", [("Wildgrowth Archaic", "{2/G}"), ("Magmablood Archaic", "{2/R}")]
)
def test_monocolored_hybrid_cards_render_their_cost(name: str, pip: str) -> None:
    env = managym.Env(seed=3)
    env.reset(
        [
            managym.PlayerConfig("a", {name: 30, "Mountain": 15, "Forest": 15}),
            managym.PlayerConfig("b", {"Island": 60}),
        ]
    )
    assert pip in capture_text_decision(env).text


def test_monocolored_hybrid_cost_reaches_text() -> None:
    """The capture names hybrid colors; a {2/color} card failed to render."""
    env = priority_root((), ("Reigning Victor",))
    assert "{2/R}{2/W}{2/B}" in capture_text_decision(env).text


def test_deflecting_palm_source_choice_and_shield_reach_text() -> None:
    env = priority_root(("Deflecting Palm",), ("Mountain", "Plains", "Plains"))
    _choose(env, "Deflecting Palm")
    asked = _advance_quietly(
        env, lambda d: any(a.description.startswith("Select") for a in d.actions)
    )
    assert render_decision(asked.capture_json).text == asked.text
    pick = next((a for a in asked.actions if "(Mountain)" in a.description), None)
    assert pick, [a.description for a in asked.actions]
    submit_response(env, asked, pick.reference)
    shielded = _advance_quietly(env, lambda d: "Effect 1:" in d.text)
    assert "The next time Mountain would deal damage to that player" in shielded.text
