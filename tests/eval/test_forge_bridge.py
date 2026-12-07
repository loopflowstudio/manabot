"""Exercise the pinned, zero-fork controller when provisioned, without Torch."""

from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from time import sleep

from pydantic import ValidationError
import pytest

from manabot.eval.forge import bridge
from manabot.eval.forge.bridge import BridgeError, _line, forge_worker
from manabot.eval.forge.decks import smoke_fdn_deck
from manabot.eval.forge.protocol import MAX_LINE, Decision, GameRequest, Reply
from manabot.eval.forge.run import main
from manabot.eval.forge.setup import _extract, launch_files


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
                    if option.targets and "stack" not in fixtures:
                        continue
                    targets = option.targets[:1]
                    selected_targets += len(targets)
                    return Reply(action="play", choices=[index], targets=targets)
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
