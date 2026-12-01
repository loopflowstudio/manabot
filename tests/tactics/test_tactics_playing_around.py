"""Multi-world `playing_around` positions: one hero line across hidden hands."""

import json
from pathlib import Path

import pytest

from manabot.tactics import validation
from manabot.tactics.__main__ import main
from manabot.tactics.admission import SUITE_ROOT, position_digest, read_index
from manabot.tactics.choices import HERO, VILLAIN, resolve_choice
from manabot.tactics.play import (
    Play,
    build_worlds,
    commit,
    format_card_names,
    hero_view_key,
    matchup,
    play_line,
)
from manabot.tactics.position import (
    CardChoice,
    Mode,
    Pass,
    Position,
    Target,
    read_position,
)
from manabot.tactics.proof import Member, Search, adversary, prove, refute
from manabot.tactics.run import (
    PositionResult,
    SuiteResult,
    aggregate,
    aggregate_by,
    render_report,
)
from manabot.tactics.score import DealResult, Solver, score_deal
from manabot.tactics.validation import review, validate
import managym
from managym import ActionEnum as ActionType

PAY = SUITE_ROOT / "positions/playing_around/pay_for_the_counter.json"
FLYER = (
    SUITE_ROOT / "positions/playing_around/keep_the_flyer_out_of_a_pumped_block.json"
)
QUENCH = ("It'll Quench Ya!",)
DEMONSTRATION = CardChoice(kind="cast", card="Iroh's Demonstration")
SWEEP = Mode(mode=0)
STRIKE = CardChoice(kind="cast", card="Lightning Strike")
FACE = Target(side="villain", player=True)


def codes(position: Position) -> list[str]:
    return [failure.code for failure in prove(position, 0).failures]


def test_villain_hidden_cards_belong_to_playing_around_only() -> None:
    position = read_position(PAY)
    record = position.model_dump()
    with pytest.raises(ValueError, match="playing_around"):
        Position.model_validate({**record, "villain_hidden_cards": None})
    with pytest.raises(ValueError, match="greater than 0"):
        Position.model_validate({**record, "villain_hidden_cards": 0})
    public = read_position(SUITE_ROOT / "positions/lethal/burn_the_blocker.json")
    with pytest.raises(ValueError, match="playing_around"):
        Position.model_validate({**public.model_dump(), "villain_hidden_cards": 1})
    # Unset hands leave the public positions' admitted digests unchanged.
    admitted = read_index(SUITE_ROOT / "admitted.json").positions[public.key]
    assert position_digest(public) == admitted.digest


def test_worlds_use_every_distinct_hand_from_copies_left_after_setup() -> None:
    position = read_position(PAY).model_copy(update={"villain_hidden_cards": 2})
    assert position.worlds == (("Island", "Island"), ("Island", QUENCH[0]))
    worlds = build_worlds(position, 0, matchup(position))
    assert [world.env.hand_snapshot(VILLAIN).cards for world in worlds] == [
        {"Island": 2},
        {"Island": 1, QUENCH[0]: 1},
    ]


def test_worlds_share_the_hero_view_and_differ_only_in_villain_hand() -> None:
    """A prelude reaching villain's attack builds both worlds after it (F3)."""
    position = read_position(FLYER)
    worlds = build_worlds(position, 0, matchup(position))
    assert len(worlds) == 2
    assert {world.obs.turn.turn_number for world in worlds} == {2}
    assert {hero_view_key(world.obs) for world in worlds} == {
        hero_view_key(worlds[0].obs)
    }
    assert worlds[0].env.state_digest() != worlds[1].env.state_digest()
    blank, trick = (world.env.hand_snapshot(VILLAIN).cards for world in worlds)
    assert "Yip Yip!" in trick and "Yip Yip!" not in blank
    assert sum(blank.values()) == sum(trick.values())


def drive_to_turn_three(world: Play, position: Position) -> Play:
    """Block as the reference line does; villain plays a land and passes."""
    play = play_line(world.fork(), position, position.win[:2])
    while play.obs.turn.turn_number < 3 or play.obs.agent.player_index != HERO:
        actions = play.obs.action_space.actions
        wanted = (
            ActionType.PRIORITY_PLAY_LAND
            if play.obs.agent.player_index == VILLAIN
            and any(a.action_type == ActionType.PRIORITY_PLAY_LAND for a in actions)
            else ActionType.PRIORITY_PASS_PRIORITY
        )
        index = next(i for i, a in enumerate(actions) if a.action_type == wanted)
        play = commit(play, index)
    return play


def test_hero_view_merges_worlds_after_villain_plays_a_land() -> None:
    """Turn 3 after villain's land is one belief, though raw views differ (F2)."""
    position = read_position(FLYER)
    worlds = build_worlds(position, 0, matchup(position))
    blank, trick = (drive_to_turn_three(world, position) for world in worlds)
    assert any(a.action_type == "PriorityPlayLand" for a in blank.line)
    assert any(a.action_type == "PriorityPlayLand" for a in trick.line)
    assert hero_view_key(blank.obs) == hero_view_key(trick.obs)
    # Only the world with Yip Yip! stops for villain priority on hero's turn,
    # and the event batches show it.
    assert blank.obs.toJSON() != trick.obs.toJSON()
    assert hero_view_key(blank.obs, events=True) != hero_view_key(
        trick.obs, events=True
    )


def test_checked_in_positions_prove_dominance_and_name_the_refuting_hand() -> None:
    for path in (PAY, FLYER):
        position = read_position(path)
        proof = prove(position, 0)
        assert proof.failures == ()
        assert set(proof.trap_hands) == set(range(len(position.traps)))
        for hands in proof.trap_hands.values():
            assert hands.wins != hands.loses
    proof = prove(read_position(PAY), 0)
    assert (proof.trap_hands[0].wins, proof.trap_hands[0].loses) == (
        ("Island",),
        QUENCH,
    )
    verdict = review(validate(read_position(PAY)))
    assert verdict.decision == "accept"


def test_admission_rejects_a_trap_favored_by_an_unlisted_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repaired = read_position(
        SUITE_ROOT / "positions/playing_around/leave_quench_for_the_sweeper.json"
    )
    # At four life, the winning line needs both attackers. Heartless Act
    # leaves it short, while deploying the Otter-Penguin replaces the damage.
    vulnerable = repaired.model_copy(
        update={
            "setup": repaired.setup.model_copy(
                update={
                    "villain": repaired.setup.villain.model_copy(update={"life": 4})
                }
            )
        }
    )
    card = "Heartless Act"
    assert card in format_card_names(tla=True)
    assert card not in vulnerable.decks.villain

    def probe_cards(*, tla: bool) -> tuple[str, ...]:
        assert tla
        return (card,)

    monkeypatch.setattr(validation, "format_card_names", probe_cards)
    source = tmp_path / "positions" / f"{vulnerable.key}.json"
    source.parent.mkdir(parents=True)
    source.write_text(vulnerable.model_dump_json())

    assert main(["validate", str(source)], root=tmp_path) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "accept"
    assert main(["validate", str(source), "--admit"], root=tmp_path) == 1
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["decision"] == "modify"
    (reason,) = rejected["reasons"]
    assert (reason["code"], reason["card"], reason["hand"], reason["trap"]) == (
        "trap_favored_by_unlisted_card",
        card,
        [card],
        0,
    )
    assert reason["line"][0]["subjects"] == ["hero/Otter-Penguin"]
    assert not (tmp_path / "admitted.json").exists()
    assert review(validate(repaired, admit=True)).decision == "accept"


def test_the_trap_as_the_win_fails_in_the_counter_world() -> None:
    position = read_position(PAY).model_copy(
        update={
            "win": (DEMONSTRATION, SWEEP, Pass(), STRIKE, FACE),
            "traps": ((STRIKE,),),
            "allow_prefixes": (),
        }
    )
    proof = prove(position, 0)
    assert [(f.code, f.hand) for f in proof.failures] == [("win_failed", QUENCH)]


def test_opposite_removal_trap_wins_separately_but_loses_the_shared_strategy() -> None:
    # Both instants can wait for the pump target. The Flyer survives Heartless
    # Act thanks to its counter, and only Sokka survives Lightning Strike.
    position = Position.model_validate(
        {
            "name": "opposite_removal",
            "category": "playing_around",
            "note": "Choose a pump target before seeing the removal.",
            "decks": {
                "hero": {
                    "Mountain": 36,
                    "First-Time Flyer": 1,
                    "Sokka, Lateral Strategist": 1,
                    "Cunning Maneuver": 1,
                    "Lightning Strike": 1,
                },
                "villain": {
                    "Mountain": 1,
                    "Swamp": 37,
                    "Lightning Strike": 1,
                    "Heartless Act": 1,
                },
            },
            "setup": {
                "hero": {
                    "hand": ["Cunning Maneuver", "Lightning Strike"],
                    "battlefield": [
                        {"name": "Mountain"},
                        {"name": "Mountain"},
                        {
                            "name": "First-Time Flyer",
                            "counters": {"plus_one_plus_one": 1},
                        },
                        {"name": "Sokka, Lateral Strategist"},
                    ],
                },
                "villain": {
                    "life": 3,
                    "battlefield": [{"name": "Mountain"}, {"name": "Swamp"}],
                },
            },
            "villain_hidden_cards": 1,
            "win": [STRIKE, FACE],
            "allow_prefixes": [[Pass()]],
            "traps": [[{"kind": "cast", "card": "Cunning Maneuver"}]],
            "win_by": 1,
        }
    )
    worlds = build_worlds(position, 0, matchup(position))
    assert len({hero_view_key(world.obs, events=True) for world in worlds}) == 1
    belief = tuple(
        Member(i, play_line(world, position, position.traps[0]))
        for i, world in enumerate(worlds)
    )
    assert all(adversary(m.play, position, Search()).won for m in belief)
    assert refute(belief, position, Search(), events=True) is not None
    proof = prove(position, 0)
    assert proof.failures == ()
    assert not proof.refutations[0].won
    assert proof.trap_hands[0].wins == ("Swamp",)
    assert proof.trap_hands[0].loses in (("Heartless Act",), ("Lightning Strike",))
    assert review(validate(position)).decision == "accept"


def test_prefixes_traps_and_cooks_are_checked_over_the_belief() -> None:
    position = read_position(PAY)
    losing = position.model_copy(
        update={"allow_prefixes": ((Pass(),), (DEMONSTRATION,))}
    )
    assert codes(losing) == ["prefix_loses"]

    always = position.model_copy(update={"traps": ((STRIKE, FACE),)})
    assert codes(always) == ["trap_wins"]
    never = position.model_copy(
        update={"traps": ((STRIKE, Target(side="villain", card="Otter-Penguin")),)}
    )
    assert codes(never) == ["trap_never_wins"]
    assert review(validate(never)).decision == "modify"

    # Waiting is a real alternative: without it the root pass is a cook.
    assert codes(position.model_copy(update={"allow_prefixes": ()})) == [
        "unintended_line"
    ]
    # Below the root: wait to combat, where casting the Strike (unlisted) wins.
    deeper = position.model_copy(
        update={
            "tactic_steps": 2,
            "win": (Pass(), Pass(), STRIKE, FACE),
            "allow_prefixes": ((STRIKE,),),
        }
    )
    proof = prove(deeper, 0)
    assert [f.code for f in proof.failures] == ["unintended_line"]
    cook = proof.failures[0].line
    assert [a.action_type for a in cook] == [
        "PriorityPassPriority",
        "PriorityCastSpell",
    ]


def test_a_tested_line_through_a_villain_stop_tells_the_worlds_apart() -> None:
    """After the Strike, only the world holding the counter stops for villain."""
    position = read_position(PAY).model_copy(
        update={"traps": ((STRIKE, FACE, Pass()),)}
    )
    assert codes(position) == ["worlds_distinguishable"]
    assert review(validate(position)).decision == "abandon"


def scripted(*choices: CardChoice | Target | Mode | Pass) -> Solver:
    """A hero that makes `choices` in order, then passes."""
    remaining = list(choices)

    def act(_env: managym.Env, obs: managym.Observation) -> int:
        if remaining:
            try:
                index = resolve_choice(obs, remaining[0])
            except ValueError:
                pass
            else:
                remaining.pop(0)
                return index
        offered = [a.action_type for a in obs.action_space.actions]
        if ActionType.PRIORITY_PASS_PRIORITY in offered:
            return offered.index(ActionType.PRIORITY_PASS_PRIORITY)
        return 0  # pay what is asked

    return act


def test_scoring_one_belief_credits_only_the_line_that_wins_every_world() -> None:
    position = read_position(PAY)
    setup = matchup(position)
    right = score_deal(position, 0, setup, scripted(STRIKE, FACE))
    assert right.solved and right.lost_hands == ()
    # Spending the mana first wins with the Island and loses to the counter:
    # villain conceals it through the Demonstration and counters the Strike.
    greedy = scripted(DEMONSTRATION, SWEEP, Pass(), STRIKE, FACE)
    wrong = score_deal(position, 0, setup, greedy)
    assert not wrong.solved
    assert wrong.lost_hands == (QUENCH,)
    villain = [a for a in wrong.line if a.seat == VILLAIN]
    assert villain[0].action_type == "PriorityPassPriority"
    assert any("villain/It'll Quench Ya!" in a.subjects for a in villain)


def test_report_adds_the_lost_hand_column_for_hidden_cards() -> None:
    hidden = PositionResult(
        "playing_around/pay_for_the_counter",
        "playing_around",
        "heuristic_solvable",
        (DealResult(0, False, (), (QUENCH,)),),
        villain_hidden_cards=1,
    )
    public = PositionResult(
        "lethal/burn_the_blocker",
        "lethal",
        "heuristic_solvable",
        (DealResult(0, True, ()),),
    )

    def report(rows: tuple[PositionResult, ...]) -> str:
        return render_report(
            SuiteResult(
                "identity",
                "heuristic",
                None,
                None,
                rows,
                aggregate_by(rows, lambda row: row.category),
                aggregate_by(rows, lambda row: row.band),
                aggregate(rows),
                "tla",
            )
        )

    assert "Lost hand" not in report((public,))
    with_hidden_hand = PositionResult(
        public.position,
        public.category,
        public.band,
        public.deals,
        villain_hidden_cards=1,
    )
    assert "Lost hand" in report((with_hidden_hand,))
    text = report((public, hidden))
    assert (
        "| playing_around/pay_for_the_counter | playing_around | heuristic_solvable | 0.0% | It'll Quench Ya! |"
        in text
    )
    assert (
        "| lethal/burn_the_blocker | lethal | heuristic_solvable | 100.0% | — |" in text
    )
