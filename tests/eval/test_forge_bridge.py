"""Exercise the pinned, zero-fork controller when provisioned, without Torch."""

from io import BytesIO
import json
from os import pathsep
from pathlib import Path
import subprocess
import sys
import tarfile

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
)
from manabot.eval.forge.run import main
from manabot.eval.forge.setup import JAR, _extract, launch_files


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
