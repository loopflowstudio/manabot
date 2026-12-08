from collections import Counter
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from manabot.tactics.__main__ import main
from manabot.tactics.admission import (
    INDEX_NAME,
    SUITE_ROOT,
    load_suite,
    position_digest,
    read_index,
    record_admissions,
)
from manabot.tactics.ladder import Ladder, SolveCount
from manabot.tactics.position import (
    CardChoice,
    Decks,
    Position,
    Target,
    read_position,
)
from manabot.tactics.proof import prove
from manabot.tactics.run import score_suites
from manabot.tactics.validation import Validation, review, validate
import managym

LETHAL = SUITE_ROOT / "positions/lethal/burn_the_blocker.json"


def test_ladder_and_review_use_one_proved_deal() -> None:
    validation = validate(read_position(LETHAL))
    assert validation.proof is not None
    assert validation.proof.seed == 0
    assert validation.proof.nodes > 0
    assert validation.proof.failures == ()
    assert validation.ladder is not None
    assert validation.ladder.random == SolveCount(solved=2, trials=32)
    assert validation.ladder.heuristic.trials == 1
    assert review(validation).decision == "accept"

    ladder = Ladder(
        random=SolveCount(solved=7, trials=32),
        heuristic=SolveCount(solved=1, trials=1),
    )
    easy = validation.model_copy(update={"ladder": ladder})
    assert ladder.band == "heuristic_solvable"
    assert review(easy).decision == "modify"
    assert [reason.code for reason in review(easy).reasons] == ["too_easy"]
    assert review(easy, attempt=3).decision == "abandon"
    assert review(Validation()).reasons[0].code == "ladder_failed"


def test_validation_abandons_bad_builds_illegal_choices_and_failed_win() -> None:
    position = read_position(LETHAL)
    hero = position.setup.hero
    villain = position.setup.villain
    bad_hand = position.model_copy(
        update={
            "setup": position.setup.model_copy(
                update={"hero": hero.model_copy(update={"hand": ("Undefined card",)})}
            )
        }
    )
    illegal = position.model_copy(
        update={
            "win": (CardChoice(kind="cast", card="Island"), *position.win[1:]),
        }
    )
    ambiguous = position.model_copy(
        update={
            "decks": Decks(
                hero=position.decks.hero,
                villain={**position.decks.villain, "Island": 37, "First-Time Flyer": 2},
            ),
            "setup": position.setup.model_copy(
                update={
                    "villain": villain.model_copy(
                        update={
                            "battlefield": (
                                *villain.battlefield,
                                villain.battlefield[0],
                            ),
                        }
                    ),
                }
            ),
            "win": (
                *position.win[:2],
                Target(side="villain", card="First-Time Flyer"),
                *position.win[3:],
            ),
        }
    )
    fails_to_win = position.model_copy(
        update={
            "setup": position.setup.model_copy(
                update={"villain": villain.model_copy(update={"life": 20})}
            )
        }
    )
    short_deck = position.model_copy(
        update={
            "decks": position.decks.model_copy(
                update={"hero": {**position.decks.hero, "Mountain": 1}}
            )
        }
    )
    for candidate, code in (
        (bad_hand, "build_error"),
        (short_deck, "build_error"),
        (illegal, "illegal_choice"),
        (ambiguous, "ambiguous_choice"),
        (fails_to_win, "win_failed"),
    ):
        validation = validate(candidate)
        assert validation.ladder is None
        verdict = review(validation)
        assert verdict.decision == "abandon"
        assert [reason.code for reason in verdict.reasons] == [code]


def test_construction_rejects_hidden_villain_cards_and_mixed_library() -> None:
    position = read_position(LETHAL)
    hidden = position.model_copy(
        update={
            "setup": position.setup.model_copy(
                update={
                    "villain": position.setup.villain.model_copy(
                        update={"hand": ("Island",)}
                    )
                }
            )
        }
    )
    mixed = position.model_copy(
        update={
            "decks": Decks(
                hero={**position.decks.hero, "Mountain": 37, "Island": 1},
                villain=position.decks.villain,
            )
        }
    )
    for candidate, code in (
        (hidden, "hidden_villain_card"),
        (mixed, "nonuniform_library"),
    ):
        verdict = review(validate(candidate))
        assert verdict.decision == "abandon"
        assert [reason.code for reason in verdict.reasons] == [code]


def test_cli_admits_and_scores_in_two_workers_with_repeatable_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "suite"
    positions = root / "positions" / "lethal"
    positions.mkdir(parents=True)
    position = read_position(LETHAL)
    path = positions / LETHAL.name
    path.write_bytes(LETHAL.read_bytes())
    duplicate = position.model_copy(update={"name": "second_deal"})
    second = positions / "second_deal.json"
    second.write_text(duplicate.model_dump_json())

    assert main(["validate", str(path)], root=root) == 0
    accepted = json.loads(capsys.readouterr().out)
    assert accepted["decision"] == "accept"
    assert not (root / INDEX_NAME).exists()
    assert main(["validate", str(path), "--admit"], root=root) == 0
    assert json.loads(capsys.readouterr().out) == accepted
    with pytest.raises(ValueError, match="second_deal is missing"):
        load_suite(root)
    assert main(["validate", str(second), "--admit"], root=root) == 0
    assert len(load_suite(root).positions) == 2

    for turn in (1, 2):
        out = tmp_path / f"score-{turn}"
        assert (
            main(
                [
                    "score",
                    "--solver",
                    "random",
                    "--out",
                    str(out),
                    "--workers",
                    "2",
                ],
                root=root,
            )
            == 0
        )
    for file in ("results.json", "report.md"):
        assert (tmp_path / "score-1" / file).read_bytes() == (
            tmp_path / "score-2" / file
        ).read_bytes()
    result = json.loads((tmp_path / "score-1" / "results.json").read_bytes())
    assert result["subset"] == "all"
    assert len(result["positions"]) == 2
    for row in result["positions"]:
        assert len(row["deals"]) == 32
        assert all(deal["line"] for deal in row["deals"])
        assert row["solved"] == 2
    assert result["overall"]["trials"] == 64
    assert result["categories"]["lethal"]["positions"] == 2

    with pytest.raises(SystemExit):
        main(
            [
                "score",
                "--checkpoint",
                str(tmp_path / "missing.safetensors"),
                "--out",
                str(tmp_path / "missing"),
            ],
            root=root,
        )
    assert not (tmp_path / "missing").exists()

    out = tmp_path / "failed"
    unreadable = tmp_path / "unreadable.safetensors"
    unreadable.write_bytes(b"not a checkpoint")
    assert (
        main(
            ["score", "--checkpoint", str(unreadable), "--out", str(out)],
            root=root,
        )
        == 1
    )
    failure_report = json.loads((out / "results.json").read_bytes())
    assert len(failure_report["positions"]) == 2
    assert all(
        row["failed"] and row["rate"] is None for row in failure_report["positions"]
    )
    assert failure_report["overall"] is None
    assert "2 position(s) failed" in (out / "report.md").read_text()

    # One worker serves both solvers: a checkpoint that fails to open fails
    # only its own jobs, and the same child then scores the next solver.
    broken, heuristic = score_suites(
        load_suite(root), (unreadable, "heuristic"), workers=1
    )
    assert all(row.failed for row in broken.positions)
    assert broken.backend == "torch"
    assert heuristic.backend is None
    assert [row.failed for row in heuristic.positions] == [None, None]
    assert heuristic.overall is not None and heuristic.overall.trials == 2

    path.write_text(position.model_copy(update={"note": "Changed."}).model_dump_json())
    with pytest.raises(ValueError, match="stale admission digest"):
        load_suite(root)


def test_checked_in_admissions_bind_current_positions_and_replay_wins() -> None:
    launch = load_suite(SUITE_ROOT, "tla-launch")
    assert len(launch.positions) == 40
    assert len({entry.position.category for entry in launch.positions}) == 10
    tla = load_suite(SUITE_ROOT, "tla")
    assert {row.position.key for row in launch.positions} < {
        row.position.key for row in tla.positions
    }
    assert (
        sum(entry.position.category == "playing_around" for entry in tla.positions) >= 6
    )
    suite = load_suite(SUITE_ROOT)
    categories = Counter(entry.position.category for entry in suite.positions)
    hidden = categories.pop("playing_around")
    assert hidden >= 10
    assert len(categories) == 10
    assert min(categories.values()) >= 10
    for entry in suite.positions:
        assert entry.admission.digest == position_digest(entry.position)


def test_admission_identity_uses_referenced_definitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    position = Position.model_validate(
        {
            "name": "definition_references",
            "category": "lethal",
            "note": "Exercise references in the position digest.",
            "decks": {"hero": {"Mountain": 40}, "villain": {"Island": 40}},
            "setup": {
                "hero": {"tokens": [{"key": "token.food"}]},
                "villain": {"tokens": [{"key": "token.treasure"}]},
            },
            "prelude": [{"kind": "cast", "card": "Iroh's Demonstration"}],
            "win": [{"kind": "activate", "card": "Food Token"}],
            "allow_prefixes": [
                [{"kind": "block", "card": "First-Time Flyer", "attacker": "Gray Ogre"}]
            ],
            "traps": [[{"kind": "activate", "card": "Treasure Token"}]],
            "win_by": 1,
        }
    )
    changed_definitions = managym.definitions_digest([])
    definitions_digest = Mock(wraps=managym.definitions_digest)
    monkeypatch.setattr(managym, "definitions_digest", definitions_digest)
    no_catalog_dump = Mock(side_effect=AssertionError("position digests use Rust"))
    monkeypatch.setattr(managym, "card_definitions_json", no_catalog_dump)
    monkeypatch.setattr(managym, "content_pool", no_catalog_dump)

    original = position_digest(position)
    definitions_digest.assert_called_once_with(
        {
            "Mountain",
            "Island",
            "token.food",
            "token.treasure",
            "Iroh's Demonstration",
            "Food Token",
            "First-Time Flyer",
            "Gray Ogre",
            "Treasure Token",
        }
    )
    definitions_digest.return_value = changed_definitions
    assert position_digest(position) != original


def test_admission_digest_rejects_an_unknown_definition() -> None:
    position = read_position(LETHAL)
    unknown_card = position.model_copy(
        update={
            "win": (CardChoice(kind="cast", card="Undefined card"), *position.win[1:])
        }
    )
    with pytest.raises(ValueError, match="unknown card definition: Undefined card"):
        position_digest(unknown_card)


@pytest.mark.parametrize(
    "key",
    sorted(read_index(SUITE_ROOT / INDEX_NAME).positions),
)
def test_checked_in_admissions_reprove_win_prefixes_and_traps(key: str) -> None:
    position = read_position(SUITE_ROOT / "positions" / f"{key}.json")
    admission = read_index(SUITE_ROOT / INDEX_NAME).positions[key]
    proof = prove(position, admission.seed)
    assert proof.failures == ()
    assert proof.nodes <= admission.nodes


def test_tla_scope_keeps_the_launch_roster_as_admissions_grow(tmp_path: Path) -> None:
    position = read_position(LETHAL)
    later = position.model_copy(update={"name": "later_tla_position"})
    villain = position.setup.villain
    broader = position.model_copy(
        update={
            "name": "broader_catalog",
            "decks": Decks(
                hero=position.decks.hero,
                villain={"Island": 38, "First-Time Flyer": 1, "Wind Drake": 1},
            ),
            "setup": position.setup.model_copy(
                update={
                    "villain": villain.model_copy(
                        update={
                            "battlefield": (
                                villain.battlefield[0],
                                villain.battlefield[1].model_copy(
                                    update={"name": "Wind Drake"}
                                ),
                            )
                        }
                    )
                }
            ),
        }
    )
    admitted = read_index(SUITE_ROOT / INDEX_NAME).positions[position.key]

    def write_candidate(candidate: Position) -> Path:
        path = tmp_path / "positions" / f"{candidate.key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(candidate.model_dump_json())
        return path

    record_admissions(tmp_path, {write_candidate(position): admitted})
    index_path = tmp_path / INDEX_NAME
    index = read_index(index_path)
    index_path.write_text(
        index.model_copy(update={"tla_launch": (position.key,)}).model_dump_json()
    )
    frozen = load_suite(tmp_path, "tla-launch")
    record_admissions(
        tmp_path,
        {
            write_candidate(candidate): admitted.model_copy(
                update={"digest": position_digest(candidate)}
            )
            for candidate in (later, broader)
        },
    )

    full = load_suite(tmp_path)
    launch = load_suite(tmp_path, "tla-launch")
    tla = load_suite(tmp_path, "tla")
    assert {row.position.key for row in tla.positions} == {position.key, later.key}
    assert {row.position.key for row in full.positions} == {
        position.key,
        later.key,
        broader.key,
    }
    assert [row.position.key for row in launch.positions] == [position.key]
    assert launch.identity == frozen.identity
    assert full.identity != launch.identity

    index = read_index(index_path)
    index_path.write_text(
        index.model_copy(update={"tla_launch": (broader.key,)}).model_dump_json()
    )
    with pytest.raises(ValueError, match="TLA launch position.*ineligible deck"):
        load_suite(tmp_path, "tla-launch")
