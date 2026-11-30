"""Ingestion tests use public 17Lands evidence and a small authored control."""

from collections import Counter
import gzip
import json
from pathlib import Path

from manabot.infra.identity import file_sha256
from manabot.tactics.ingest.__main__ import run, verify
from manabot.tactics.ingest.reconstruct import ability_sources, catalog, reconstruct
from manabot.tactics.ingest.replay_archive import lookup, replay_turns
from manabot.tactics.ingest.turn import Board, ExtractedTurn, Provenance, Recorded
from manabot.tactics.ingest.verification import verify_turn
from manabot.tactics.play import build_position, matchup
from manabot.tactics.position import read_position

FIXTURES = Path(__file__).with_name("fixtures")


def test_public_turn_treats_the_zero_filled_opponent_snapshot_as_unplayed(
    tmp_path: Path,
) -> None:
    # A projected row and card names from the TLA PremierDraft replay archive,
    # https://www.17lands.com/public_datasets (CC BY 4.0).
    csv_bytes = (FIXTURES / "tla_waterbend_turn.csv").read_bytes()
    archive = tmp_path / "tla.csv.gz"
    archive.write_bytes(gzip.compress(csv_bytes)[:-5])
    counts: Counter[str] = Counter()
    turns = list(
        replay_turns(
            archive,
            "fixture",
            "2026-11-30",
            lookup(FIXTURES / "tla_waterbend_cards.csv", "name"),
            {
                "192834": "Waterbend {oX}: Creatures you control have base power and "
                "toughness X/X until end of turn. X can't be 0. Activate only during your turn."
            },
            "mythic",
            counts,
        )
    )
    (turn,) = turns
    assert counts == {"archive_rows": 1, "games_read": 1, "truncated_archive": 1}
    assert turn.hero.hand == ("Forecasting Fortune Teller",)
    assert turn.villain.life == 16
    assert turn.recorded.eot_life == 0
    assert turn.recorded.blockers == ("Jeong Jeong, the Deserter",)

    cards = catalog()
    activations, gaps = ability_sources(turn, cards, turn.recorded.abilities)
    assert not gaps
    assert activations == ({"Katara, Water Tribe's Hope"},)
    position, gaps = reconstruct(turn, cards)
    assert position is not None, gaps
    root = build_position(position, 0, matchup(position))
    assert any(
        p.characteristics.name == "Clue" and p.is_token
        for p in root.obs.agent_permanents
    )
    assert all(
        p.tapped
        for p in root.obs.opponent_permanents
        if p.characteristics.name in {"Forest", "Island"}
    )
    verified = verify_turn(turn, cards)
    assert verified.position is not None, verified.reason
    assert verified.position.prelude
    assert verified.diagnostics.forced_all_responses is True


def test_controls_and_output_are_reproducible(tmp_path: Path) -> None:
    # Derived from the authored burn_the_blocker control. Source omits target
    # and mode, so the engine must complete both to clear the blocker.
    turn = ExtractedTurn(
        key="burn_control",
        turn=6,
        provenance=Provenance(
            source="17lands",
            locator="fixture",
            retrieved="2026-11-30",
            extractor="fixture",
            source_sha256="0" * 64,
        ),
        hero=Board(
            life=20,
            hand=("Iroh's Demonstration",),
            lands=("Mountain", "Mountain"),
            creatures=("First-Time Flyer",),
        ),
        villain=Board(life=2, hand_count=2, creatures=("First-Time Flyer",)),
        hero_deck={"Mountain": 36, "Iroh's Demonstration": 2, "First-Time Flyer": 2},
        villain_deck={"First-Time Flyer": 1},
        recorded=Recorded(
            casts=("Iroh's Demonstration",),
            attackers=("First-Time Flyer",),
            damage=2,
            eot_life=0,
        ),
    )
    missing = turn.model_copy(
        update={
            "key": "missing_card",
            "villain_deck": {"Example Unimplemented Card": 1},
        }
    )
    first, second = tmp_path / "first", tmp_path / "second"
    run(iter((turn, missing)), Counter(), first)
    run(iter((turn, missing)), Counter(), second)
    for path in ("candidates.jsonl", "gaps.json", "positions/burn_control.json"):
        assert file_sha256(first / path) == file_sha256(second / path)
    approved, rejected = [
        json.loads(row)["verification"]
        for row in (first / "candidates.jsonl").read_text().splitlines()
    ]
    assert approved["status"] == "verified"
    assert approved["diagnostics"]["forced_all_responses"] is True
    assert rejected["status"] == "rejected"
    assert rejected["gaps"][0] == {
        "kind": "missing_card",
        "detail": "Example Unimplemented Card",
        "blocking": True,
    }
    output = first / "positions" / "burn_control.json"
    position = read_position(output)
    assert [choice.kind for choice in position.win] == [
        "cast",
        "mode",
        "target",
        "attack",
    ]
    assert position.traps
    assert verify(output) == 0
