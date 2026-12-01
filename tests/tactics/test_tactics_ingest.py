"""Ingestion tests use public 17Lands evidence and a small authored control."""

from collections import Counter
from collections.abc import Iterator
import gzip
import json
from pathlib import Path

from pytest import CaptureFixture, MonkeyPatch, raises

from manabot.infra.identity import file_sha256
from manabot.tactics import proof as tactics_proof
from manabot.tactics.admission import SUITE_ROOT
from manabot.tactics.choices import HERO, PlayedAction, native_name
from manabot.tactics.ingest import (
    __main__ as ingest_cli,
    turn_search,
    verification as ingest_verification,
)
from manabot.tactics.ingest.__main__ import run, verify
from manabot.tactics.ingest.reconstruct import ability_sources, catalog, reconstruct
from manabot.tactics.ingest.replay_archive import lookup, replay_turns
from manabot.tactics.ingest.turn import (
    Ability,
    Board,
    ExtractedTurn,
    Gap,
    Provenance,
    Recorded,
    Verification,
)
from manabot.tactics.ingest.turn_search import Completion, RecordedChoices
from manabot.tactics.ingest.verification import verify_turn
from manabot.tactics.play import Play, build_position, commit, matchup, play_line
from manabot.tactics.position import (
    CardChoice,
    Decks,
    Decline,
    Line,
    Mode,
    Pass,
    Pay,
    PermanentSetup,
    Position,
    SeatSetup,
    Setup,
    Target,
    read_position,
)
from manabot.tactics.proof import NodeLimit, Proof, Search, prove
from manabot.tactics.validation import validate
import managym

FIXTURES = Path(__file__).with_name("fixtures")
PROVENANCE = Provenance(
    source="17lands",
    locator="fixture",
    retrieved="2026-11-30",
    extractor="fixture",
    source_sha256="0" * 64,
)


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
    assert turn.limited_set == "tla"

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
    assert verified.tested_move == 7


def test_controls_and_output_are_reproducible(tmp_path: Path) -> None:
    # Derived from the authored burn_the_blocker control. Source omits target
    # and mode, so the engine must complete both to clear the blocker.
    turn = ExtractedTurn(
        key="burn_control",
        turn=6,
        provenance=PROVENANCE,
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


def test_completions_are_deduplicated_ranked_and_checked_until_one_passes(
    monkeypatch: MonkeyPatch,
) -> None:
    turn = ExtractedTurn(
        key="ranked_completions",
        provenance=PROVENANCE,
        hero=Board(life=20, lands=("Mountain",), hand=("Mountain",)),
        villain=Board(life=1, hand_count=0),
        hero_deck={"Mountain": 40},
        villain_deck={},
        recorded=Recorded(eot_life=0),
    )
    main = native_name(managym.StepEnum.PRECOMBAT_MAIN_STEP)
    combat = native_name(managym.StepEnum.COMBAT_BEGIN)
    action_types = {
        "mode": managym.ActionEnum.CHOOSE_MODE,
        "pass": managym.ActionEnum.PRIORITY_PASS_PRIORITY,
        "pay": managym.ActionEnum.TAP_FOR_COST,
    }

    def completed(line: Line, steps: tuple[str, ...], life: int) -> Completion:
        trace = tuple(
            PlayedAction(
                HERO,
                1,
                step,
                0,
                native_name(action_types[choice.kind]),
                (),
                None,
                None,
                None,
            )
            for choice, step in zip(line, steps, strict=True)
        )
        return Completion(line, (), trace, life)

    first = completed((Mode(mode=1),), (main,), -1)
    exact = completed((Mode(mode=2),), (main,), 0)
    paid = completed((Pay(card="Mountain"), *exact.line), (main, main), 0)
    passed = completed((Pass(), *exact.line), (main, main), 0)
    delayed = completed(exact.line, (combat,), 0)
    tried: list[Completion] = []

    def completions(
        _root: Play, _position: Position, _recorded: RecordedChoices, *, node_limit: int
    ) -> Iterator[Completion]:
        assert node_limit > 0
        yield from (first, exact, paid, passed, delayed)

    def check(
        key: str,
        gaps: tuple[Gap, ...],
        _root: Play,
        position: Position,
        result: Completion,
        seed: int,
        _setup: managym.GameSetup,
        budget: Search,
    ) -> Verification:
        assert budget.used == len(tried)
        budget.visit()
        tried.append(result)
        if result is first:
            return Verification(key=key, status="verified", position=position)
        return Verification(
            key=key,
            status="replay_consistent",
            reason="win_failed",
            seed=seed,
            gaps=gaps,
        )

    monkeypatch.setattr(ingest_verification, "completion", completions)
    monkeypatch.setattr(ingest_verification, "verify_completion", check)
    monkeypatch.setattr(ingest_verification, "COMPLETION_LIMIT", 3)
    assert verify_turn(turn, catalog()).status == "verified"
    assert tried == [exact, delayed, first]


def test_refuted_completion_stops_before_later_cuts(monkeypatch: MonkeyPatch) -> None:
    position = read_position(
        Path(__file__).with_name("positions") / "greedy_block.json"
    )
    setup = matchup(position)
    root = build_position(position, 0, setup)
    win = play_line(root.fork(), position, position.win)
    traps = (*position.traps, (position.win[0], Decline(card="First-Time Flyer")))
    result = Completion(position.win, traps, win.line, 0)
    assert len(tuple(ingest_verification.proof_candidates(root, position, result))) == 2
    tried: list[Line] = []

    def check(
        candidate: Position,
        seed: int,
        *,
        setup: managym.GameSetup,
        budget: Search,
    ) -> Proof:
        tried.append(candidate.prelude)
        return prove(candidate, seed, setup=setup, budget=budget)

    monkeypatch.setattr(ingest_verification, "prove", check)
    checked = ingest_verification.verify_completion(
        position.key, (), root, position, result, 0, setup, Search(100)
    )
    assert (checked.status, checked.reason) == ("replay_consistent", "win_failed")
    assert tried == [()]


def test_ingestion_reports_solver_node_limit_as_incomplete(
    monkeypatch: MonkeyPatch,
) -> None:
    position = read_position(SUITE_ROOT / "positions/lethal/burn_the_blocker.json")
    setup = matchup(position)
    root = build_position(position, 0, setup)
    win = play_line(root.fork(), position, position.win)
    result = Completion(position.win, position.traps, win.line, 0)

    def time_out(
        _position: Position,
        _setup: managym.GameSetup,
        _seeds: tuple[int, ...],
        _kind: str,
    ) -> None:
        raise NodeLimit("difficulty screen exhausted its defense budget")

    monkeypatch.setattr(ingest_verification, "solve_count", time_out)
    checked = ingest_verification.verify_completion(
        position.key, (), root, position, result, 0, setup, Search(1_000)
    )
    assert (checked.status, checked.reason) == (
        "replay_consistent",
        "adversary_incomplete",
    )


def test_ingestion_uses_explicit_limited_set_for_offline_verification(
    tmp_path: Path, capsys: CaptureFixture[str], monkeypatch: MonkeyPatch
) -> None:
    flyer = "Healer's Hawk"
    turn = ExtractedTurn(
        key="double_burst",
        limited_set="fdn",
        provenance=PROVENANCE,
        hero=Board(
            life=20,
            lands=("Mountain",) * 4,
            creatures=(flyer,),
            hand=("Burst Lightning",) * 2,
        ),
        villain=Board(life=5, hand_count=0),
        hero_deck={"Mountain": 37, flyer: 1, "Burst Lightning": 2},
        villain_deck={},
        recorded=Recorded(
            casts=("Burst Lightning",) * 2, attackers=(flyer,), eot_life=0
        ),
    )
    run(iter((turn,)), Counter(), tmp_path / "results")
    path = tmp_path / "results/positions/double_burst.json"
    position = read_position(path)
    assert "limited_set" not in json.loads(path.read_text())
    row = json.loads((path.parents[1] / "candidates.jsonl").read_text())
    assert row["turn"]["limited_set"] == "fdn"
    tla = ingest_verification.ingest_format("TLA")
    assert validate(position, deck_format=tla).errors[0].code == "build_error"
    monkeypatch.setattr("sys.argv", ["ingest", "verify", str(path), "--set", "FDN"])
    assert ingest_cli.main() == 0
    output = capsys.readouterr().out
    assert "suite = accept" in output
    assert "proof deals" in output

    monkeypatch.setattr("sys.argv", ["ingest", "verify", str(path), "--set", "badset"])
    assert ingest_cli.main() == 1
    assert "unknown booster set" in capsys.readouterr().err

    invalid = turn.model_copy(update={"limited_set": "badset"})
    with raises(ValueError, match="unknown booster set"):
        verify_turn(invalid, catalog())


def test_easy_turn_stays_in_funnel_without_a_position(tmp_path: Path) -> None:
    flyer = "First-Time Flyer"
    turn = ExtractedTurn(
        key="easy_attack",
        provenance=PROVENANCE,
        hero=Board(life=20, creatures=(flyer,)),
        villain=Board(life=1, hand_count=0),
        hero_deck={"Mountain": 39, flyer: 1},
        villain_deck={},
        recorded=Recorded(attackers=(flyer,), eot_life=0),
    )
    out = tmp_path / "results"
    run(iter((turn,)), Counter(), out)
    assert not list((out / "positions").iterdir())
    verdict = json.loads((out / "candidates.jsonl").read_text())["verification"]
    assert verdict["status"] == "replay_consistent"
    assert verdict["reason"] == "too_easy"
    assert verdict["diagnostics"]["random_wins"] == 10


def test_variable_targets_cover_unrecorded_blockers_without_tapping_attackers(
    monkeypatch: MonkeyPatch,
) -> None:
    creature = "Otter-Penguin"
    wave = "Crashing Wave"
    turn = ExtractedTurn(
        key="wave",
        limited_set="tla",
        provenance=PROVENANCE,
        hero=Board(
            life=20, hand=(wave,), lands=("Island",) * 4, creatures=(creature,) * 2
        ),
        villain=Board(life=4, hand_count=0, creatures=(creature,) * 2),
        hero_deck={"Island": 37, wave: 1, creature: 2},
        villain_deck={creature: 2},
        recorded=Recorded(casts=(wave,), attackers=(creature,) * 2, eot_life=0),
    )
    manual_taps: set[tuple[PlayedAction, ...]] = set()

    def track_payment(play: Play, index: int) -> Play:
        if (
            play.obs.action_space.actions[index].action_type
            == managym.ActionEnum.TAP_FOR_COST
        ):
            manual_taps.add(play.line)
        return commit(play, index)

    cards = catalog()
    monkeypatch.setattr(turn_search, "commit", track_payment)
    result = verify_turn(turn, cards)
    assert result.position is not None, result.reason
    target = Target(side="villain", card=creature)
    assert result.position.win[:5] == (
        CardChoice(kind="cast", card=wave),
        Mode(mode=2),
        target,
        target,
        Pay(),
    )
    position, _ = reconstruct(turn, cards)
    assert position is not None
    payment = play_line(
        build_position(position, 0, matchup(position)),
        position,
        result.position.win[:4],
    )
    assert any(
        action.action_type == managym.ActionEnum.TAP_FOR_COST
        for action in payment.obs.action_space.actions
    )
    assert manual_taps
    assert payment.line not in manual_taps


def test_unsupported_battlefield_objects_are_classified_before_build() -> None:
    cards = catalog()
    turn = ExtractedTurn(
        key="board_gaps",
        provenance=PROVENANCE,
        hero=Board(
            life=20, creatures=("Meditation Pools", "Invasion Submersible", "Clue")
        ),
        villain=Board(life=2, hand_count=0, creatures=("Avatar Yangchen",)),
        hero_deck={"Meditation Pools": 1, "Invasion Submersible": 1, "Forest": 38},
        villain_deck={"Avatar Yangchen": 1},
        recorded=Recorded(),
    )
    position, gaps = reconstruct(turn, cards)
    assert position is None
    assert {gap.detail for gap in gaps if gap.blocking} == {
        "animated_permanent:Meditation Pools",
        "animated_permanent:Invasion Submersible",
        "animated_permanent:Clue",
        "transformed_face:Avatar Yangchen",
    }

    copied = turn.model_copy(
        update={
            "hero": Board(life=20, creatures=("Joo Dee, One of Many",) * 2),
            "villain": Board(life=2, hand_count=0),
            "hero_deck": {"Joo Dee, One of Many": 1, "Swamp": 39},
            "villain_deck": {},
        }
    )
    position, gaps = reconstruct(copied, cards)
    assert position is None
    assert [gap.detail for gap in gaps if gap.blocking] == [
        "token_copy:Joo Dee, One of Many"
    ]


def test_ability_matching_canonicalizes_the_source_on_both_sides() -> None:
    turn = ExtractedTurn(
        key="self_references",
        provenance=PROVENANCE,
        hero=Board(creatures=("Fire Nation Cadets",), noncreatures=("Clue",)),
        villain=Board(),
        hero_deck={},
        villain_deck={},
        recorded=Recorded(),
    )
    matched, gaps = ability_sources(
        turn,
        catalog(),
        (
            Ability(text="{o2}, Sacrifice CARDNAME: Draw a card."),
            Ability(text="{o2}: Fire Nation Cadets gets +1/+0 until end of turn."),
        ),
    )
    assert not gaps
    assert matched == ({"Clue"}, {"Fire Nation Cadets"})


def test_opponent_activation_is_a_gap_but_mana_and_triggers_are_ignored() -> None:
    observed = Recorded(
        opponent_abilities=(
            Ability(text="{oT}, Sacrifice CARDNAME: Add one mana of any color."),
            Ability(text="When CARDNAME enters, create a Clue token."),
        )
    )
    turn = ExtractedTurn(
        key="opponent_activation",
        provenance=PROVENANCE,
        hero=Board(life=20),
        villain=Board(life=2, hand_count=0),
        hero_deck={"Forest": 40},
        villain_deck={},
        recorded=observed,
    )
    cards = catalog()
    position, gaps = reconstruct(turn, cards)
    assert position is not None and not gaps
    observed = observed.model_copy(
        update={
            "opponent_abilities": (
                *observed.opponent_abilities,
                Ability(text="{o1}: Put a fire counter on CARDNAME."),
            )
        }
    )
    position, gaps = reconstruct(turn.model_copy(update={"recorded": observed}), cards)
    assert position is None
    assert [(gap.kind, gap.detail, gap.blocking) for gap in gaps] == [
        ("ambiguous", "opponent_ability", True)
    ]


def test_ingestion_proves_the_first_target_before_the_later_attack() -> None:
    attacker = "Ty Lee, Artful Acrobat"
    blocker = "Water Tribe Captain"
    turn = ExtractedTurn(
        key="double_strike",
        provenance=PROVENANCE,
        hero=Board(
            life=7,
            lands=("Mountain",) * 3,
            creatures=(attacker,),
            hand=("Lightning Strike", "Lightning Strike", "Mountain"),
        ),
        villain=Board(life=10, hand_count=0, creatures=(blocker,)),
        hero_deck={"Lightning Strike": 2, "Mountain": 37, attacker: 1},
        villain_deck={},
        recorded=Recorded(
            lands=("Mountain",), casts=("Lightning Strike",) * 2, attackers=(attacker,)
        ),
        previous_attacks=(blocker,),
    )
    result = verify_turn(turn, catalog())
    assert result.position is not None, result.reason
    assert result.pro_line is not None
    assert result.pro_line[0] == CardChoice(kind="cast", card="Lightning Strike")
    assert result.pro_line[-1] == CardChoice(kind="attack", card=attacker)
    assert result.tested_move == len(result.position.prelude) == 1
    assert result.position.win[0] == Target(side="villain", player=True)
    assert result.trap_lines == result.position.traps
    assert all(
        len(line) == 1 and isinstance(line[0], Target) for line in result.trap_lines
    )


def test_proof_adapts_to_new_damage_prompt_and_verify_uses_suite(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    ground = CardChoice(kind="attack", card="Canyon Crawler")
    flyer = CardChoice(kind="attack", card="First-Time Flyer")
    position = Position(
        name="alternate_blocks",
        category="lethal",
        note="An unblocked flyer deals lethal even if the Crawler is double blocked.",
        decks=Decks(
            hero={"Forest": 38, ground.card: 1, flyer.card: 1}, villain={"Forest": 40}
        ),
        setup=Setup(
            hero=SeatSetup(
                battlefield=(
                    PermanentSetup(name=flyer.card, counters={"plus_one_plus_one": 1}),
                    PermanentSetup(name=ground.card),
                )
            ),
            villain=SeatSetup(
                life=2, battlefield=(PermanentSetup(token="token.ally"),) * 2
            ),
        ),
        prelude=(ground,),
        win=(flyer, Decline(card="Ally")),
        traps=((Decline(card=flyer.card),),),
        win_by=1,
    )
    setup = matchup(position)
    saw_modal = False

    def step(play: Play, index: int) -> Play:
        nonlocal saw_modal
        saw_modal |= (
            play.obs.action_space.action_space_type == managym.ActionSpaceEnum.MODAL
        )
        return commit(play, index)

    monkeypatch.setattr(tactics_proof, "commit", step)
    proof = prove(position, 0, setup=setup)
    assert not proof.failures
    assert all(action.mode is None for action in proof.win)
    assert saw_modal

    path = tmp_path / "alternate_blocks.json"
    path.write_text(position.model_dump_json())
    assert verify(path) == 1
    output = capsys.readouterr().out
    assert "suite = modify (1 proof deals)" in output
    assert "too_easy" in output
