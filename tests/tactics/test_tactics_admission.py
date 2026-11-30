from collections import Counter
import json
from pathlib import Path
from typing import get_args

import pytest

from manabot.tactics.__main__ import main
from manabot.tactics.admission import (
    INDEX_NAME,
    SUITE_ROOT,
    load_suite,
    position_digest,
)
from manabot.tactics.ladder import Ladder, SolveCount
from manabot.tactics.play import (
    build_position,
    continuation,
    finish,
    finished,
    matchup,
    play_line,
    solved,
)
from manabot.tactics.position import CardChoice, Decks, Family, Target, read_position
from manabot.tactics.proof import NodeBudget, Proof, ProofFailure, probe_draws, prove
from manabot.tactics.validation import Validation, review, validate

LETHAL = SUITE_ROOT / "positions/lethal/burn_the_blocker.json"
POSITIONS = Path(__file__).with_name("positions")


@pytest.mark.parametrize(
    ("source", "decision", "random_wins", "deals"),
    [
        (LETHAL, "accept", 2, 1),
        (POSITIONS / "flyer_attacks_alone.json", "modify", 11, 1),
        (POSITIONS / "hold_quench.json", "modify", 11, 8),
    ],
)
def test_ladder_reviews_constructed_tactics(
    source: Path, decision: str, random_wins: int, deals: int
) -> None:
    validation = validate(read_position(source))
    assert validation.seeds == tuple(range(deals))
    assert all(proof.nodes > 0 and not proof.failures for proof in validation.proofs)
    assert validation.ladder is not None
    assert validation.ladder.random.solved == random_wins
    assert validation.ladder.random.trials == 32
    assert (
        validation.ladder.heuristic.trials == validation.ladder.flat_mc.trials == deals
    )
    verdict = review(validation)
    assert verdict.decision == decision
    if verdict.reasons:
        assert [reason.code for reason in verdict.reasons] == ["too_easy"]
        assert verdict.reasons[0].rate == validation.ladder.random
        assert review(validation, attempt=3).decision == "abandon"


def test_proof_reports_cooks_traps_and_incomplete_search() -> None:
    position = read_position(POSITIONS / "flyer_attacks_alone.json")
    setup = position.setup.model_copy(
        update={"villain": position.setup.villain.model_copy(update={"life": 1})}
    )
    easy = position.model_copy(update={"setup": setup})
    verdict = review(validate(easy))
    assert verdict.decision == "modify"
    witnesses = [reason for reason in verdict.reasons if reason.line]
    assert [reason.code for reason in witnesses] == ["trap_wins", "unintended_line"]
    for witness in witnesses:
        assert witness.seed == 0
        assert witness.line[0].subjects == ("hero/Otter-Penguin",)
        assert witness.line[0].declared is True
    incomplete = review(validate(position, node_limit=1))
    assert incomplete.decision == "modify"
    assert "adversary_incomplete" in {reason.code for reason in incomplete.reasons}


def test_draw_probe_has_its_own_node_allowance() -> None:
    position = read_position(LETHAL)
    controls = prove(position, 0)
    assert not controls.failures
    setup = matchup(position)
    budget = NodeBudget(controls.nodes + 2000)
    with budget.reserve(controls.nodes) as control:
        assert prove(position, 0, setup=setup, budget=control) == controls
    assert budget.used == controls.nodes

    unknown = probe_draws(position, 0, setup, NodeBudget(0))
    assert unknown.draws_possible is None
    assert unknown.nodes == 0
    no_draw = probe_draws(position, 0, setup, budget)
    assert no_draw.draws_possible is False
    assert no_draw.nodes > 0
    assert budget.used == controls.nodes + no_draw.nodes


def test_review_reports_proofs_that_disagree_across_deal_seeds() -> None:
    validation = Validation(
        proofs=(Proof(1, (), 8, ()), Proof(3, (), 7, (ProofFailure("trap_wins"),)))
    )
    verdict = review(validation)
    assert verdict.decision == "modify"
    assert [reason.code for reason in verdict.reasons] == [
        "trap_wins",
        "seed_dependent",
    ]
    assert review(Validation()).reasons[0].code == "ladder_failed"

    search = SolveCount(solved=4, trials=5)
    ladder = Ladder(random=search, heuristic=search, flat_mc=search)
    assert ladder.band == "search_solvable"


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


def test_deals_advance_past_skipped_main_and_detect_an_optional_first_turn_draw() -> (
    None
):
    position = read_position(LETHAL)
    sparse = position.model_copy(
        update={
            "decks": Decks(
                hero={
                    "Mountain": 2,
                    "First-Time Flyer": 18,
                    "Iroh's Demonstration": 20,
                },
                villain=position.decks.villain,
            )
        }
    )
    checked = validate(sparse)
    assert checked.skipped_openings == (0,)
    assert checked.seeds == (1,)
    assert review(checked).decision == "accept"

    draw_spell = "Abandon Attachments"
    hero = position.setup.hero
    revised = position.model_copy(
        update={
            "decks": Decks(
                hero={**position.decks.hero, "Mountain": 34, draw_spell: 2},
                villain=position.decks.villain,
            ),
            "setup": position.setup.model_copy(
                update={
                    "hero": hero.model_copy(update={"hand": (*hero.hand, draw_spell)}),
                }
            ),
        }
    )
    proof = prove(revised, 0)
    assert not proof.failures
    assert probe_draws(revised, 0, matchup(revised), NodeBudget(2000)).draws_possible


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
    (positions / "second_deal.json").write_text(duplicate.model_dump_json())
    index = root / INDEX_NAME

    assert main(["validate", str(path)], root=root) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "accept"
    assert not index.exists()
    assert main(["validate", str(path), "--admit"], root=root) == 0
    with pytest.raises(ValueError, match="second_deal is missing"):
        load_suite(root)
    assert main(["validate", "--admit"], root=root) == 0
    assert len(load_suite(root).positions) == 2

    for turn in (1, 2):
        out = tmp_path / f"score-{turn}"
        assert (
            main(
                ["score", "--solver", "random", "--out", str(out), "--workers", "2"],
                root=root,
            )
            == 0
        )
    for file in ("results.json", "report.md"):
        assert (tmp_path / "score-1" / file).read_bytes() == (
            tmp_path / "score-2" / file
        ).read_bytes()
    result = json.loads((tmp_path / "score-1" / "results.json").read_bytes())
    assert len(result["positions"]) == 2
    assert all(row["deals"][0]["line"] for row in result["positions"])
    assert result["families"]["lethal"]["positions"] == 2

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

    path.write_text(position.model_copy(update={"note": "Changed."}).model_dump_json())
    with pytest.raises(ValueError, match="stale admission digest"):
        load_suite(root)


def test_checked_in_admissions_bind_current_positions_and_replay_controls() -> None:
    suite = load_suite(SUITE_ROOT)
    counts = Counter(entry.position.family for entry in suite.positions)
    assert sum(counts.values()) >= 36
    assert all(counts[family] >= 4 for family in get_args(Family))
    for entry in suite.positions:
        position = entry.position
        assert entry.admission.digest == position_digest(position)
        setup = matchup(position)
        for seed in entry.admission.seeds:
            root = build_position(position, seed, setup)
            win = finish(
                play_line(root, position, position.win),
                position,
                continuation(position.win_then),
            )
            assert solved(win, position)
            for trap in position.traps:
                root = build_position(position, seed, setup)
                end = play_line(root, position, trap)
                if finished(end, position):
                    assert not solved(end, position)
