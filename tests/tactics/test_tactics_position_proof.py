from pathlib import Path

import numpy as np
import pytest

from manabot.tactics.admission import SUITE_ROOT
from manabot.tactics.adversary import Search, adversary
from manabot.tactics.choices import HERO, VILLAIN, PositionError, resolve_choice
from manabot.tactics.play import (
    build_position,
    build_worlds,
    commit,
    finished,
    matchup,
    play_line,
    solved,
)
from manabot.tactics.position import (
    AbilityTarget,
    AttachmentTarget,
    CardChoice,
    Decks,
    Decline,
    Pass,
    PermanentSetup,
    Position,
    SeatSetup,
    Setup,
    Target,
    TokenSetup,
    read_position,
)
from manabot.tactics.proof import prove
from manabot.tactics.score import legal_argmax, passive_hero, score_deal
import managym
from managym.recording import read_record
from managym.replay import walk

LETHAL = SUITE_ROOT / "positions/lethal/burn_the_blocker.json"
GREEDY_BLOCK = Path(__file__).with_name("positions") / "greedy_block.json"


def test_injection_and_side_sensitive_choices() -> None:
    position = read_position(LETHAL)
    root = build_position(position, 0, matchup(position))
    assert root.obs.decklists_closed
    assert root.obs.opponent.main_counts is None
    assert root.obs.opponent_cards == []
    rallier = next(
        perm
        for perm in root.obs.opponent_permanents
        if perm.characteristics.name == "Water Tribe Rallier"
    )
    assert (rallier.tapped, rallier.damage, rallier.plus1_counters) == (True, 1, 1)
    targeting = play_line(root, position, position.win[:2])
    hero = resolve_choice(targeting.obs, Target(side="hero", card="First-Time Flyer"))
    villain = resolve_choice(
        targeting.obs, Target(side="villain", card="First-Time Flyer")
    )
    assert hero != villain
    with pytest.raises(PositionError, match="offered actions"):
        resolve_choice(targeting.obs, Target(side="hero", card="Water Tribe Rallier"))


def test_stifle_selects_the_lethal_ability_by_source() -> None:
    position = read_position(
        SUITE_ROOT / "positions/stack/pick_the_lethal_trigger.json"
    )
    root = build_position(position, 0, matchup(position))
    targeting = play_line(root, position, position.win[:1])
    warstorm = AbilityTarget(side="villain", card="Warstorm Surge")
    sharpshooter = AbilityTarget(side="villain", card="Goblin Sharpshooter")
    assert resolve_choice(targeting.obs, warstorm) != resolve_choice(
        targeting.obs, sharpshooter
    )
    with pytest.raises(PositionError, match="offered actions"):
        resolve_choice(targeting.obs, Target(side="villain", card="Warstorm Surge"))
    with pytest.raises(PositionError, match="offered actions"):
        resolve_choice(targeting.obs, AbilityTarget(side="hero", card="Warstorm Surge"))
    proof = prove(position, 0)
    assert proof.failures == ()
    assert proof.refutations[0].winner == VILLAIN
    assert proof.refutations[0].turn == 2
    target = proof.win[1]
    assert target.action_type == "ChooseTarget"
    assert target.subjects == ("villain/Warstorm Surge ability",)


def test_proof_rejects_lethal_that_depends_on_greedy_blocks() -> None:
    position = read_position(GREEDY_BLOCK)
    root = build_position(position, 0, matchup(position))
    attacks = play_line(root.fork(), position, position.win[:2])
    heuristic = managym.Heuristic()
    cooperative = attacks.fork()
    while not finished(cooperative, position):
        assert cooperative.obs.agent.player_index != HERO
        cooperative = commit(cooperative, heuristic.select_action(cooperative.obs))
    assert cooperative.line == play_line(root.fork(), position, position.win).line
    assert solved(cooperative, position)

    refutation = adversary(attacks, position, Search())
    assert not refutation.won
    held = commit(attacks.fork(), refutation.line[len(attacks.line)].index)
    assert held.line[-1].subjects == ("villain/Turtle-Duck", "hero/Serpent of the Pass")
    outcome = adversary(held, position, Search())
    assert not outcome.won
    assert any(
        action.subjects == ("villain/Walltop Sentries", "hero/First-Time Flyer")
        for action in outcome.line
    )

    proof = prove(position, 0)
    assert [failure.code for failure in proof.failures] == ["win_failed"]


def test_traps_and_cooks_use_the_deadline_and_node_budget() -> None:
    position = read_position(LETHAL)
    assert not prove(position, 0).failures
    extended = position.model_copy(update={"win_by": 3})
    proof = prove(extended, 0)
    assert [failure.code for failure in proof.failures] == [
        "trap_wins",
        "unintended_line",
    ]
    assert proof.failures[0].trap == 0
    trapped = build_position(extended, 0, matchup(extended))
    for action in proof.failures[0].line:
        trapped = commit(trapped, action.index)
    assert trapped.obs.turn.turn_number <= 3
    assert solved(trapped, extended)
    assert proof.failures[1].line
    limited = prove(position, 0, node_limit=1)
    assert limited.nodes == 1
    assert [failure.code for failure in limited.failures] == ["adversary_incomplete"]


def test_mixed_reference_line_proves_combat_trick_after_blocks() -> None:
    position = read_position(
        SUITE_ROOT / "positions/combat_tricks/hold_pump_until_blocks.json"
    )
    proof = prove(position, 0)
    assert proof.failures == ()
    assert [action.seat for action in proof.win] == [0, 1, 0, 0]
    assert proof.win[-1].action_type == "ChooseTarget"
    root = build_position(position, 0, matchup(position))
    trap = play_line(
        root, position, (CardChoice(kind="cast", card="Cunning Maneuver"),)
    )
    assert not adversary(trap, position, Search()).won


def test_blocking_position_converts_after_surviving_and_traps_lose_the_game() -> None:
    position = read_position(
        SUITE_ROOT / "positions/blocking/dont_block_inspector.json"
    )
    proof = prove(position, 0)
    assert proof.failures == ()
    win = play_line(
        build_position(position, 0, matchup(position)), position, position.win
    )
    assert solved(win, position)
    assert win.obs.turn.turn_number == 3
    assert {
        trap: (result.turn, result.winner) for trap, result in proof.refutations.items()
    } == {
        0: (2, 1),
        1: (2, 1),
    }


@pytest.mark.parametrize(
    "key",
    (
        "alpha_strike/stun_before_the_all_in",
        "holding_up/hold_reversal_for_the_crackback",
        "race/skip_only_their_combat",
        "threat_assessment/kill_the_supporting_four_power",
    ),
)
def test_launch_crackback_puzzles_prove_game_wins_and_losses(key: str) -> None:
    position = read_position(SUITE_ROOT / "positions" / f"{key}.json")
    proof = prove(position, 0)
    assert proof.failures == ()
    assert {
        index: (result.turn, result.winner)
        for index, result in proof.refutations.items()
    } == {0: (2, VILLAIN)}


@pytest.mark.parametrize(
    ("key", "traps"),
    (
        ("blocking/vehicle_can_block_now", 2),
        ("holding_up/keep_rings_for_the_manland", 1),
    ),
)
def test_defensive_puzzles_prove_real_losses_and_win_the_crackback(
    key: str, traps: int
) -> None:
    position = read_position(SUITE_ROOT / "positions" / f"{key}.json")
    proof = prove(position, 0)
    assert proof.failures == ()
    assert proof.win[-1].turn == 3
    assert {
        index: (outcome.turn, outcome.winner)
        for index, outcome in proof.refutations.items()
    } == {index: (2, VILLAIN) for index in range(traps)}


def test_race_line_binds_simultaneous_triggers_from_the_same_source() -> None:
    position = read_position(
        SUITE_ROOT / "positions/race/leave_the_temperamental_clock_home.json"
    )
    boundary = next(
        i for i, choice in enumerate(position.win) if choice.kind == "trigger"
    )
    before_trigger = play_line(
        build_position(position, 0, matchup(position)),
        position,
        position.win[:boundary],
    )
    obs = before_trigger.obs
    assert obs.action_space.action_space_type == managym.ActionSpaceEnum.ORDER_TRIGGERS
    choice = CardChoice(kind="trigger", card="Azula, On the Hunt")
    with pytest.raises(PositionError, match="resolved to"):
        resolve_choice(obs, choice)
    add_mana = resolve_choice(obs, choice.model_copy(update={"index": 0}))
    lose_life = resolve_choice(obs, choice.model_copy(update={"index": 1}))
    actions = obs.action_space.actions
    assert "Add {R}{R}" in (actions[add_mana].description or "")
    assert "Create 1 Clue token" in (actions[lose_life].description or "")


@pytest.mark.parametrize(
    ("key", "win_turn", "loss_turns"),
    (
        ("race/leave_the_temperamental_clock_home", 3, (1, 2)),
        ("race/drain_before_combat_damage", 2, (2, 2)),
        ("alpha_strike/fly_over_for_the_last_one", 1, (2,)),
    ),
)
def test_race_and_alpha_strike_puzzles_prove_both_clocks(
    key: str, win_turn: int, loss_turns: tuple[int, ...]
) -> None:
    position = read_position(SUITE_ROOT / "positions" / f"{key}.json")
    proof = prove(position, 0)
    assert proof.failures == ()
    assert proof.win[-1].turn == win_turn
    assert {
        index: (outcome.turn, outcome.winner)
        for index, outcome in proof.refutations.items()
    } == {index: (turn, VILLAIN) for index, turn in enumerate(loss_turns)}


def test_allowed_prefixes_must_win() -> None:
    position = read_position(
        SUITE_ROOT / "positions/race/clear_the_reach_before_lifelink.json"
    )
    assert prove(position, 0).failures == ()
    losing = position.model_copy(
        update={
            "allow_prefixes": (
                (
                    CardChoice(kind="attack", card="First-Time Flyer"),
                    CardChoice(kind="attack", card="Turtle-Duck"),
                ),
            )
        }
    )
    proof = prove(losing, 0)
    assert [failure.code for failure in proof.failures] == ["prefix_loses"]
    assert proof.failures[0].line[-1].turn == 2


def test_allowed_prefix_loses_at_its_first_losing_hero_step() -> None:
    """A cooperative villain reply after a losing move cannot rescue a prefix."""
    position = read_position(
        SUITE_ROOT / "positions/race/clear_the_reach_before_lifelink.json"
    )
    plains = CardChoice(kind="play_land", card="Plains")
    prefix = (
        CardChoice(kind="attack", card="First-Time Flyer"),
        CardChoice(kind="attack", card="Turtle-Duck"),
        Pass(),
        Decline(),  # villain leaves the Flyer unblocked
        CardChoice(kind="cast", card="Enter the Avatar State"),
        Target(side="hero", card="First-Time Flyer"),
        Pass(),
        Decline(),  # villain keeps both attackers home
        Decline(),
        plains,  # villain's land
        plains,  # hero's land, turn 3
    )
    rescued = position.model_copy(
        update={"allow_prefixes": (prefix,), "tactic_steps": 6}
    )
    end = play_line(build_position(rescued, 0, matchup(rescued)), rescued, prefix)
    assert [action.seat for action in end.line].count(VILLAIN) == 5
    assert adversary(end, rescued, Search()).won

    proof = prove(rescued, 0)
    assert "prefix_loses" in [failure.code for failure in proof.failures]
    loss = next(f for f in proof.failures if f.code == "prefix_loses")
    assert loss.line[1].subjects == ("hero/Turtle-Duck",)
    assert loss.line[-1].turn == 2


def test_passive_hero_loses_when_the_villain_can_block() -> None:
    position = read_position(
        SUITE_ROOT / "positions/combat_tricks/leave_two_for_the_double_hit.json"
    )

    def passive(_env: managym.Env, obs: managym.Observation) -> int:
        return passive_hero(obs)

    result = score_deal(position, 0, matchup(position), passive)
    assert not result.solved
    assert any(
        action.seat == VILLAIN
        and action.action_type == "DeclareBlocker"
        and action.declared
        for action in result.line
    )


def test_scoring_villain_attacks_whenever_a_passive_hero_would_lose() -> None:
    """The authored line spares Momo; the scoring villain sends the Cat-Owl."""
    position = read_position(
        SUITE_ROOT / "positions/race/vigilant_flyer_pays_for_a_clock.json"
    )

    def passive(_env: managym.Env, obs: managym.Observation) -> int:
        return passive_hero(obs)

    result = score_deal(position, 0, matchup(position), passive)
    assert not result.solved
    assert any(
        action.seat == VILLAIN
        and action.turn == 2
        and action.action_type == "DeclareAttacker"
        and action.subjects == ("villain/Cat-Owl",)
        and action.declared
        for action in result.line
    )


@pytest.mark.parametrize(
    "key",
    (
        "holding_up/keep_rings_for_the_manland",
        "holding_up/make_the_bolt_wait_for_the_pump",
    ),
)
def test_scoring_villain_poses_the_threat_a_passive_hero_must_answer(
    key: str,
) -> None:
    position = read_position(SUITE_ROOT / "positions" / f"{key}.json")

    def passive(_env: managym.Env, obs: managym.Observation) -> int:
        return passive_hero(obs)

    result = score_deal(position, 0, matchup(position), passive)
    assert not result.solved
    assert result.line[-1].turn == 2
    assert all(
        action.action_type
        in ("PriorityPassPriority", "DeclareAttacker", "DeclareBlocker")
        for action in result.line
        if action.seat == HERO
    )


def test_greedy_choice_ignores_padding_and_rejects_non_finite_logits() -> None:
    padded = np.array([0.1, 0.7, 0.2, np.nan, 9.0], dtype=np.float32)
    assert legal_argmax(padded, 3) == 1
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="non-finite"):
            legal_argmax(np.array([0.1, bad, 0.2], dtype=np.float32), 3)


@pytest.mark.parametrize(
    "key",
    (
        "lethal/burn_the_blocker",
        "blocking/vehicle_can_block_now",
        "playing_around/pay_for_the_counter",
        "playing_around/keep_the_flyer_out_of_a_pumped_block",
    ),
)
def test_tactics_positions_export_replay_json_and_walk(
    key: str, tmp_path: Path
) -> None:
    position = read_position(SUITE_ROOT / "positions" / f"{key}.json")
    worlds = build_worlds(position, 0, matchup(position))
    for index, play in enumerate(worlds):
        raw = play.env.snapshot().to_replay_json()
        restored = managym.GameSnapshot.from_replay_json(raw).restore()
        assert restored.state_digest() == play.env.state_digest()
        path = tmp_path / f"{position.name}_{index}.json"
        path.write_text(raw)
        replay = walk(read_record(path))
        list(replay)
        assert replay.stop is not None and replay.stop.status == "interrupted"
        assert replay.env.state_digest() == play.env.state_digest()


def test_setup_supports_graveyard_exile_tokens_ready_controller_and_auras(
    tmp_path: Path,
) -> None:
    position = Position(
        name="journaled_setup_fields",
        category="lethal",
        note="Verify graveyard, exile, tokens, ready, controller, and attached_to.",
        decks=Decks(
            hero={
                "Mountain": 35,
                "Gray Ogre": 2,
                "Hill Giant": 1,
                "Pacifism": 1,
                "Lightning Bolt": 1,
            },
            villain={"Island": 39, "Savannah Lions": 1},
        ),
        setup=Setup(
            hero=SeatSetup(
                hand=("Lightning Bolt",),
                graveyard=("Gray Ogre",),
                exile=("Gray Ogre",),
                battlefield=(
                    PermanentSetup(name="Mountain"),
                    PermanentSetup(
                        name="Hill Giant", ready=False, controller="villain"
                    ),
                    PermanentSetup(
                        name="Pacifism",
                        attached_to=AttachmentTarget(
                            side="villain", card="Savannah Lions"
                        ),
                    ),
                ),
                tokens=(TokenSetup(key="token.spirit", ready=False, tapped=True),),
                life=12,
            ),
            villain=SeatSetup(
                battlefield=(PermanentSetup(name="Savannah Lions"),),
                life=3,
            ),
        ),
        win=(Pass(),),
        traps=((Pass(),),),
        win_by=1,
    )
    play = build_position(position, 0, matchup(position))
    obs = play.obs
    assert obs.agent.life == 12
    assert obs.opponent.life == 3
    assert obs.agent.zone_counts[managym.ZoneEnum.GRAVEYARD] == 1
    assert obs.agent.zone_counts[managym.ZoneEnum.EXILE] == 1
    hero_names = {p.characteristics.name for p in obs.agent_permanents}
    villain_names = {p.characteristics.name for p in obs.opponent_permanents}
    assert "Pacifism" in hero_names
    assert any(p.tapped and p.is_summoning_sick for p in obs.agent_permanents)
    assert {"Savannah Lions", "Hill Giant"} <= villain_names
    giant = next(
        p for p in obs.opponent_permanents if p.characteristics.name == "Hill Giant"
    )
    assert giant.is_summoning_sick

    raw = play.env.snapshot().to_replay_json()
    path = tmp_path / "journaled_setup.json"
    path.write_text(raw)
    replay = walk(read_record(path))
    list(replay)
    assert replay.env.state_digest() == play.env.state_digest()
