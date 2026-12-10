"""Exercise the pinned, zero-fork controller when provisioned, without Torch."""

from io import BytesIO
import json
from os import pathsep
from pathlib import Path
import subprocess
import sys
import tarfile
from time import sleep

from pydantic import ValidationError
import pytest

from manabot.eval.forge import bridge
from manabot.eval.forge.bridge import BridgeError, _line, forge_worker
from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import (
    MAX_LINE,
    Announced,
    Decision,
    DeckCard,
    GameRequest,
    Ref,
    Reply,
    Result,
)
from manabot.eval.forge.run import main
from manabot.eval.forge.setup import JAR, _extract, launch_files
from manabot.eval.forge.translate import DecisionMetrics, translate
from managym import ActionEnum, ActionSpaceEnum, GameSetup, PlayerConfig


def test_game_clock_is_on_the_wire_and_bounded() -> None:
    deck = smoke_fdn_deck()
    request = GameRequest(seed=42, seat=0, decks=(deck, deck))
    assert json.loads(request.model_dump_json())["game_timeout_seconds"] == 120
    assert (
        GameRequest(
            seed=42, seat=0, decks=(deck, deck), game_timeout_seconds=600
        ).game_timeout_seconds
        == 600
    )
    for bad in (0, 3601, "600", True):
        with pytest.raises(ValidationError, match="game_timeout_seconds"):
            GameRequest(seed=42, seat=0, decks=(deck, deck), game_timeout_seconds=bad)


def test_forge_result_accepts_receipts_without_an_opening_digest() -> None:
    result = Result.model_validate(
        {
            "type": "result",
            "outcome": "win",
            "turns": 8,
            "bridged_decisions": 8,
            "auto_pass_no_options": 3,
            "fallbacks": [],
            "translation_errors": 0,
            "delegated_payments": 2,
            "opening_deal_mirrored": None,
        }
    )
    assert result.opening is None


def test_forge_scores_a_game_timeout_before_its_decision_timeout(
    tmp_path: Path,
) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    def respond(_prompt: Decision) -> Reply:
        sleep(1.1)
        return Reply(action="keep")

    deck = smoke_fdn_deck()
    request = GameRequest(seed=42, seat=0, decks=(deck, deck), game_timeout_seconds=1)
    with forge_worker(tmp_path / "clock.log") as play:
        assert play(request, respond).outcome == "timeout_draw"
        with pytest.raises(BridgeError, match="cannot be reused"):
            play(request, respond)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("../escape", tarfile.REGTYPE),
        ("/escape", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
    ],
)
def test_forge_archive_rejects_unsafe_members(
    tmp_path: Path, name: str, kind: bytes
) -> None:
    archive = tmp_path / "release.tar.bz2"
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = "target"
    with tarfile.open(archive, "w:bz2") as tar:
        tar.addfile(info)

    with pytest.raises(tarfile.FilterError, match="Unsafe Forge archive member"):
        _extract(archive, tmp_path / "dist")


@pytest.mark.parametrize("bad", [b'{"incomplete":', b"x" * (MAX_LINE + 1) + b"\n"])
def test_forge_rejects_incomplete_or_oversized_frames(bad: bytes) -> None:
    with pytest.raises(BridgeError, match="protocol line"):
        _line(BytesIO(bad))


def test_forge_rejects_an_unverified_worker_and_waits_for_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = tmp_path / "java"
    worker.write_text(
        f"#!{sys.executable}\n"
        "import socket, sys\n"
        "from pathlib import Path\n"
        "with socket.create_connection(('127.0.0.1', int(sys.argv[-1]))) as connection:\n"
        '    connection.sendall(b\'{"type":"hello","version":1,"token":"wrong"}\\n\')\n'
        "    assert connection.recv(1) == b''\n"
        "Path('stopped').touch()\n"
    )
    worker.chmod(0o755)
    monkeypatch.setattr(bridge, "launch_files", lambda: (worker, tmp_path, tmp_path))
    with pytest.raises(BridgeError, match="worker authentication failed") as rejected:
        with forge_worker(tmp_path / "forge.log"):
            pytest.fail("Unauthenticated worker yielded a game channel")
    assert '"wrong"' not in str(rejected.value)
    assert (tmp_path / "stopped").is_file()


def _assert_viewer_safe(prompt: Decision) -> None:
    position = prompt.position
    hands = [card for card in position.cards if card.zone == "Hand"]
    viewer = next(seat for seat in position.seats if seat.id == position.viewer)
    assert len(hands) == viewer.hand_size
    assert all(card.owner == viewer.id for card in hands)
    assert all(seat.library_size >= 0 for seat in position.seats)
    assert all(card.zone != "Library" for card in position.cards)


def test_captured_forge_positions_omit_hidden_zones() -> None:
    raw = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "managym/tests/fixtures/forge_positions.json"
        ).read_text()
    )
    assert set(raw) == {"opening", "stack", "declareAttackers", "declareBlockers"}
    for capture in raw.values():
        _assert_viewer_safe(Decision.model_validate(capture))
    assert len(raw["stack"]["position"]["stack"]) > 0
    assert len(raw["declareBlockers"]["position"]["combat"]) > 0


def test_forge_projects_printed_ability_identity(tmp_path: Path) -> None:
    try:
        java, dist, classes = launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    source = Path(__file__).with_name("data") / "ForgeAbilityIdentity.java"
    classpath = pathsep.join(map(str, (dist / JAR, classes, tmp_path)))
    subprocess.run(
        [java.with_name("javac"), "-cp", classpath, "-d", tmp_path, source],
        check=True,
        timeout=30,
    )
    subprocess.run(
        [java, "-cp", classpath, "ForgeAbilityIdentity", f"{dist}/res/languages/"],
        check=True,
        timeout=30,
    )


def test_forge_worker_plays_swapped_seats_and_counts_delegation(tmp_path: Path) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    fixtures: set[str] = set()
    exercised_players = set()
    selected_targets = 0

    def respond(prompt: Decision) -> Reply:
        nonlocal selected_targets
        _assert_viewer_safe(prompt)
        viewer = prompt.position.viewer
        method = prompt.method
        if method == "mulliganKeepHand":
            fixtures.add("opening")
            return Reply(action="keep")
        if method == "chooseSpellAbilityToPlay":
            if viewer not in exercised_players:
                exercised_players.add(viewer)
                return Reply(action="fallback")
            if prompt.position.stack:
                fixtures.add("stack")
            for index, option in enumerate(prompt.options):
                if option.kind in ("land", "spell"):
                    # Leave a response in hand until we've seen a real priority window on the stack.
                    if option.target_groups and "stack" not in fixtures:
                        continue
                    groups = [
                        group.candidates[: group.min] for group in option.target_groups
                    ]
                    selected_targets += sum(map(len, groups))
                    return Reply(
                        action="play",
                        choices=[index],
                        announced=Announced(target_groups=groups),
                    )
            return Reply(action="pass")
        if method in ("declareAttackers", "declareBlockers"):
            fixtures.add(method)
            sources, targets, choices = set(), set(), []
            for index, option in enumerate(prompt.options):
                assert option.source is not None and option.target is not None
                source, target = option.source.id, option.target.id
                if source in sources or (
                    method == "declareBlockers" and target in targets
                ):
                    continue
                choices.append(index)
                sources.add(source)
                targets.add(target)
            return Reply(action="select", choices=choices)
        return Reply(action="select", choices=list(range(prompt.min)))

    deck = smoke_fdn_deck()
    with forge_worker(tmp_path / "forge.log") as play:
        for seat in (0, 1):
            result = play(GameRequest(seed=42, seat=seat, decks=(deck, deck)), respond)
            assert result.outcome in ("win", "loss", "draw")
            assert result.turns > 0 and result.bridged_decisions > 0
            assert result.translation_errors == 0
            assert result.auto_pass_no_options > 0
            assert sum(f.reason == "policy_declined" for f in result.fallbacks) == 1
            # Identical seeds do not establish mirrored post-mulligan deals.
            assert result.opening_deal_mirrored is (None if seat == 0 else False)
    assert exercised_players == {0, 1}
    assert selected_targets > 0
    assert {
        "opening",
        "stack",
        "declareAttackers",
        "declareBlockers",
    } <= fixtures


def test_ordinary_single_blocks_do_not_delegate_combat_damage(tmp_path: Path) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    path = tmp_path / "smoke.json"
    main(["--pairs", "1", "--seed", "42", "--out", str(path)])
    receipt = json.loads(path.read_text())
    # Four one-recipient damage assignments in the second leg used to count as choices.
    assert receipt["games"] == {"wins": 1, "losses": 1, "draws": 0, "timeout_draws": 0}
    assert receipt["fallback_breakdown"] == []
    assert receipt["translation_errors"] == 0
    assert all(leg["opening"] for leg in receipt["legs"])


def test_forge_opening_digest_survives_a_changed_mulligan(tmp_path: Path) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    deck = smoke_fdn_deck()
    openings: dict[tuple[bool, int], str] = {}
    for redraw in (False, True):
        with forge_worker(tmp_path / f"opening-{redraw}.log") as play:
            for seat in (0, 1):
                mulligans = 0

                def respond(prompt: Decision) -> Reply:
                    if prompt.method != "mulliganKeepHand":
                        return Reply(action="fallback")
                    nonlocal mulligans
                    mulligans += 1
                    return Reply(
                        action="mulligan" if redraw and mulligans == 1 else "keep"
                    )

                result = play(
                    GameRequest(seed=42, seat=seat, decks=(deck, deck)), respond
                )
                assert result.outcome != "timeout_draw"
                assert mulligans == (2 if redraw else 1)
                assert result.opening
                openings[redraw, seat] = result.opening
    for seat in (0, 1):
        assert openings[False, seat] == openings[True, seat]


@pytest.mark.parametrize(
    ("source_name", "land", "mana_cost", "counter_count", "mode_callback"),
    [
        ("Felidar Savior", "Plains", 4, 1, False),
        ("Apothecary Stomper", "Blossoming Sands", 6, 2, False),
        ("Apothecary Stomper", "Blossoming Sands", 6, 2, True),
    ],
)
def test_forge_places_simultaneous_triggers_with_native_order_and_targets(
    tmp_path: Path,
    source_name: str,
    land: str,
    mana_cost: int,
    counter_count: int,
    mode_callback: bool,
) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    deck = [
        DeckCard(name=land, count=22),
        DeckCard(name="Hinterland Sanctifier", count=6),
        DeckCard(name=source_name, count=6),
        DeckCard(name="Moment of Triumph", count=6),
    ]
    opponent = [
        DeckCard(name="Island", count=20),
        DeckCard(name="Aegis Turtle", count=20),
    ]
    setup = GameSetup(
        [
            PlayerConfig(name, {card.name: card.count for card in cards})
            for name, cards in [("A", deck), ("B", opponent)]
        ],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    expected_modes = [0] if source_name == "Apothecary Stomper" else []
    accepted_order = None
    selected_target = None
    observed_order = False
    resolved_counter = False

    def respond(prompt: Decision) -> Reply:
        nonlocal accepted_order, selected_target, observed_order, resolved_counter
        _assert_viewer_safe(prompt)
        position = prompt.position
        cards = {card.id: card for card in position.cards}
        if accepted_order is not None:
            stacked = [
                item
                for item in position.stack
                if item.kind == "trigger" and item.source is not None
            ]
            if mode_callback:
                stacked = [item for item in stacked if item.source.id in accepted_order]
            if [item.source.id for item in stacked] == accepted_order:
                observed_order = True
                assert stacked[-1].announced.target_groups == [
                    [Ref(kind="card", id=selected_target)]
                ]
                assert stacked[-1].announced.modes == expected_modes
        if selected_target in cards:
            resolved_counter |= (
                counter_count in cards[selected_target].counters.values()
            )

        if prompt.method == "mulliganKeepHand":
            return Reply(action="keep")
        if mode_callback and prompt.method == "orderAndPlaySimultaneousSa":
            return Reply(action="fallback")
        if prompt.method in ("orderAndPlaySimultaneousSa", "chooseModeForAbility"):
            waiting = position.pending_triggers
            targeted = next(
                (
                    i
                    for i, trigger in enumerate(waiting)
                    if trigger.source is not None
                    and cards[trigger.source.id].name == source_name
                ),
                None,
            )
            if targeted is None or (not mode_callback and len(waiting) < 2):
                return Reply(action="fallback")
            picked_target = False

            def choose(_env, observation, _loss):
                nonlocal picked_target
                space = observation.action_space
                if space.action_space_type == ActionSpaceEnum.ORDER_TRIGGERS:
                    return targeted if not picked_target else 0
                if space.action_space_type == ActionSpaceEnum.MODAL:
                    return next(
                        i
                        for i, action in enumerate(space.actions)
                        if action.action_type == ActionEnum.CHOOSE_MODE
                        and action.mode_index == 0
                    )
                kind = (
                    ActionEnum.DECLINE_CHOICE
                    if picked_target
                    else ActionEnum.CHOOSE_TARGET
                )
                index = next(
                    i
                    for i, action in enumerate(space.actions)
                    if action.action_type == kind
                )
                picked_target = True
                return index

            reply = translate(prompt, setup, choose, DecisionMetrics(), seed=42)
            assert reply.action == "place_triggers", reply
            assert reply.triggers[0].index == targeted
            assert reply.triggers[0].announced.modes == expected_modes
            (group,) = reply.triggers[0].announced.target_groups
            (target,) = group
            if accepted_order is None:
                selected_target = target.id
                accepted_order = [
                    waiting[trigger.index].source.id
                    for trigger in reversed(reply.triggers)
                ]
            return reply
        if prompt.method == "chooseSpellAbilityToPlay":
            if position.stack:
                return Reply(action="pass")
            has_sanctifier = any(
                card.name == "Hinterland Sanctifier"
                and card.zone == "Battlefield"
                and card.controller == position.viewer
                for card in cards.values()
            )
            untapped_lands = sum(
                card.name == land
                and card.zone == "Battlefield"
                and card.controller == position.viewer
                and not card.tapped
                for card in cards.values()
            )
            # Keep an instant and open mana so Forge publishes priority with both triggers stacked.
            can_observe_stack = untapped_lands > mana_cost and any(
                card.name == "Moment of Triumph" and card.zone == "Hand"
                for card in cards.values()
            )
            for i, option in enumerate(prompt.options):
                if (
                    option.kind == "land"
                    or option.name == "Hinterland Sanctifier"
                    or (
                        accepted_order is None
                        and has_sanctifier
                        and can_observe_stack
                        and option.name == source_name
                    )
                ):
                    return Reply(action="play", choices=[i], announced=Announced())
            return Reply(action="pass")
        return Reply(action="fallback")

    with forge_worker(tmp_path / "forge.log") as play:
        result = play(GameRequest(seed=42, seat=0, decks=(deck, opponent)), respond)
    assert result.outcome in ("win", "loss", "draw")
    assert result.translation_errors == 0
    assert accepted_order is not None
    assert observed_order
    assert resolved_counter
    assert not any(
        fallback.method in ("orderAndPlaySimultaneousSa", "chooseModeForAbility")
        and fallback.reason != "policy_declined"
        for fallback in result.fallbacks
    )


def test_forge_confirms_optional_library_trigger_from_its_native_choice(
    tmp_path: Path,
) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    deck = [
        DeckCard(name="Island", count=22),
        DeckCard(name="Micromancer", count=10),
        DeckCard(name="Opt", count=8),
    ]
    opponent = [
        DeckCard(name="Island", count=20),
        DeckCard(name="Aegis Turtle", count=20),
    ]
    setup = GameSetup(
        [
            PlayerConfig(name, {card.name: card.count for card in cards})
            for name, cards in [("A", deck), ("B", opponent)]
        ],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    confirmations = 0

    def respond(prompt: Decision) -> Reply:
        nonlocal confirmations
        _assert_viewer_safe(prompt)
        if prompt.method == "mulliganKeepHand":
            return Reply(action="keep")
        if prompt.method == "chooseSpellAbilityToPlay":
            for i, option in enumerate(prompt.options):
                if option.kind == "land" or (
                    option.name == "Micromancer" and confirmations < 2
                ):
                    return Reply(action="play", choices=[i], announced=Announced())
            return Reply(action="pass")
        if prompt.method == "confirmTrigger":
            resolving = prompt.position.resolving
            assert resolving is not None and resolving.kind == "trigger"
            assert all(item.id != resolving.id for item in prompt.position.stack)

            def choose(_env, observation, _loss):
                space = observation.action_space
                assert space.action_space_type == ActionSpaceEnum.MODAL
                mode = int(confirmations == 0)
                return next(
                    i
                    for i, action in enumerate(space.actions)
                    if action.mode_index == mode
                )

            reply = translate(prompt, setup, choose, DecisionMetrics(), seed=42)
            assert reply.action == "select", reply
            assert reply.choices == [int(confirmations > 0)]
            confirmations += 1
            return reply
        return Reply(action="fallback")

    with forge_worker(tmp_path / "forge.log") as play:
        result = play(GameRequest(seed=42, seat=0, decks=(deck, opponent)), respond)
    assert result.outcome in ("win", "loss", "draw")
    assert result.translation_errors == 0
    assert confirmations == 2
    assert not any(fallback.method == "confirmTrigger" for fallback in result.fallbacks)
    # Forge still chooses the specific library card after acceptance.
    assert [
        fallback.card
        for fallback in result.fallbacks
        if fallback.method == "chooseSingleCardForZoneChange"
    ] == ["Micromancer"]


def test_forge_plays_cast_announcements_using_dual_land_mana(tmp_path: Path) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    deck = [
        DeckCard(name="Rugged Highlands", count=22),
        DeckCard(name="Burst Lightning", count=8),
        DeckCard(name="Abrade", count=5),
        DeckCard(name="Wildwood Scourge", count=5),
    ]
    opponent = [
        DeckCard(name="Forest", count=20),
        DeckCard(name="Ornithopter", count=20),
    ]
    requested = set()
    stacked = set()
    abrade_target = None
    abrade_resolved = False
    scourge_resolved = False

    def respond(prompt: Decision) -> Reply:
        nonlocal abrade_target, abrade_resolved, scourge_resolved
        position = prompt.position
        cards = {card.id: card for card in position.cards}
        abrade_resolved |= (
            abrade_target in cards and cards[abrade_target].zone == "Graveyard"
        )
        scourge_resolved |= any(
            card.name == "Wildwood Scourge"
            and card.zone == "Battlefield"
            and card.controller == position.viewer
            and card.power == 2
            for card in position.cards
        )
        for item in position.stack:
            if item.source is not None and item.controller == position.viewer:
                name = cards[item.source.id].name
                stacked.add(
                    (
                        name,
                        item.announced.kicked,
                        item.announced.x,
                        tuple(item.announced.modes),
                    )
                )
        if prompt.method == "mulliganKeepHand":
            return Reply(action="keep")
        if prompt.method != "chooseSpellAbilityToPlay":
            return Reply(action="select", choices=list(range(prompt.min)))
        if any(item.controller == position.viewer for item in position.stack):
            return Reply(action="pass")
        lands = sum(
            card.name == "Rugged Highlands"
            and card.zone == "Battlefield"
            and card.controller == position.viewer
            and not card.tapped
            for card in position.cards
        )
        for index, option in enumerate(prompt.options):
            if option.kind == "land":
                return Reply(action="play", choices=[index], announced=Announced())
            if option.name == "Burst Lightning":
                if lands < 5:
                    continue
                announced = Announced(
                    kicked=("Burst Lightning", False, None, ()) in stacked,
                    target_groups=[[Ref(kind="player", id=1 - position.viewer)]],
                )
            elif option.name == "Wildwood Scourge":
                if lands < 3:
                    continue
                announced = Announced(x=2)
            elif option.name == "Abrade":
                creatures = [
                    card.id
                    for card in position.cards
                    if card.name == "Ornithopter" and card.zone == "Battlefield"
                ]
                if not creatures:
                    continue
                announced = Announced(
                    modes=[0], target_groups=[[Ref(kind="card", id=creatures[0])]]
                )
            else:
                continue
            signature = (
                option.name,
                announced.kicked,
                announced.x,
                tuple(announced.modes),
            )
            if signature not in requested:
                requested.add(signature)
                if option.name == "Abrade":
                    abrade_target = announced.target_groups[0][0].id
                return Reply(action="play", choices=[index], announced=announced)
        return Reply(action="pass")

    with forge_worker(tmp_path / "forge.log") as play:
        result = play(GameRequest(seed=42, seat=0, decks=(deck, opponent)), respond)
    assert result.translation_errors == 0
    assert requested == {
        ("Burst Lightning", False, None, ()),
        ("Burst Lightning", True, None, ()),
        ("Abrade", False, None, (0,)),
        ("Wildwood Scourge", False, 2, ()),
    }
    assert {
        ("Burst Lightning", False, None, ()),
        ("Burst Lightning", True, None, ()),
    } <= stacked
    assert abrade_resolved and scourge_resolved
    assert result.delegated_payments > 0
    assert all(
        f.method not in ("chooseColor", "chooseModeForAbility")
        for f in result.fallbacks
    )


@pytest.mark.parametrize("same_controller", [False, True])
def test_forge_replays_run_away_together_target_pair(
    tmp_path: Path, same_controller: bool
) -> None:
    try:
        launch_files()
    except RuntimeError as error:
        pytest.skip(str(error))

    deck = [
        DeckCard(name="Island", count=18),
        DeckCard(name="Wind Drake", count=14),
        DeckCard(name="Run Away Together", count=8),
    ]
    opponent = [
        DeckCard(name="Island", count=20),
        DeckCard(name="Fog Bank", count=20),
    ]
    setup = GameSetup(
        [
            PlayerConfig(name, {card.name: card.count for card in cards})
            for name, cards in (("A", deck), ("B", opponent))
        ],
        decklists="closed",
        mana_payment=("auto", "auto"),
    )
    announced = None
    saw_stack = False
    metrics = DecisionMetrics()

    def respond(prompt: Decision) -> Reply:
        nonlocal announced, saw_stack
        position = prompt.position
        cards = {card.id: card for card in position.cards}
        for item in position.stack:
            if item.source is None or cards[item.source.id].name != "Run Away Together":
                continue
            groups = item.announced.target_groups
            assert list(map(len, groups)) == [1, 1]
            assert (
                cards[groups[0][0].id].controller != cards[groups[1][0].id].controller
            )
            if not same_controller:
                assert item.announced == announced
                reply = translate(
                    prompt,
                    setup,
                    lambda _env, obs, _loss: next(
                        i
                        for i, action in enumerate(obs.action_space.actions)
                        if action.action_type == ActionEnum.PRIORITY_PASS_PRIORITY
                    ),
                    metrics,
                    seed=42,
                )
                assert reply.action == "pass", reply
                saw_stack = True
        if prompt.method == "mulliganKeepHand":
            return Reply(action="keep")
        if prompt.method != "chooseSpellAbilityToPlay":
            return Reply(action="select", choices=list(range(prompt.min)))
        if position.stack:
            return Reply(action="pass")
        for index, option in enumerate(prompt.options):
            if option.kind == "land":
                return Reply(action="play", choices=[index], announced=Announced())
        untapped_islands = sum(
            card.name == "Island"
            and card.zone == "Battlefield"
            and card.controller == position.viewer
            and not card.tapped
            for card in cards.values()
        )
        if announced is None and untapped_islands >= 4:
            for index, option in enumerate(prompt.options):
                if option.name != "Run Away Together":
                    continue
                assert [(group.min, group.max) for group in option.target_groups] == [
                    (1, 1),
                    (1, 1),
                ]
                mine = [
                    target
                    for target in option.target_groups[0].candidates
                    if cards[target.id].controller == position.viewer
                ]
                others = [
                    target
                    for target in option.target_groups[1].candidates
                    if cards[target.id].controller != position.viewer
                ]
                if not mine or not others or (same_controller and len(mine) < 2):
                    continue
                second = mine[1] if same_controller else others[0]
                announced = Announced(target_groups=[[mine[0]], [second]])
                return Reply(action="play", choices=[index], announced=announced)
        for index, option in enumerate(prompt.options):
            if option.name == "Wind Drake":
                return Reply(action="play", choices=[index], announced=Announced())
        return Reply(action="pass")

    with forge_worker(tmp_path / "forge.log") as play:
        result = play(GameRequest(seed=42, seat=0, decks=(deck, opponent)), respond)
    rejected = [
        fallback
        for fallback in result.fallbacks
        if fallback.card == "Run Away Together" and fallback.reason == "rejected_reply"
    ]
    assert announced is not None
    assert len(rejected) == int(same_controller)
    assert result.translation_errors == int(same_controller)
    assert saw_stack == (not same_controller)
