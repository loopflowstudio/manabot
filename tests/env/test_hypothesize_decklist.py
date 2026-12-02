"""Python callers supply a deck to search a closed game from one seat."""

from struct import unpack

import numpy as np
import pytest

from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.disclosure import DecklistDisclosure


def _game(
    *,
    disclosure: DecklistDisclosure = "closed",
    decision_memory: bool = False,
    foretell: bool = False,
) -> tuple[managym.Env, managym.Observation]:
    opponent = {"Mountain": 30, "Sozin's Comet": 10} if foretell else {"Mountain": 40}
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("viewer", {"Forest": 40}),
            managym.PlayerConfig("opponent", opponent, {"Plains": 2}),
        ],
        decklists=disclosure,
        mana_payment=("auto", "auto"),
    )
    env = managym.Env(
        seed=7,
        decision_memory=decision_memory,
        decision_memory_include_own=decision_memory,
    )
    observation, _ = env.reset(setup)
    return env, keep_opening_hands(env, observation)


def _play_land(
    env: managym.Env, observation: managym.Observation
) -> managym.Observation:
    action = next(
        i
        for i, offer in enumerate(observation.action_space.actions)
        if offer.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
    )
    return env.step(action)[0]


def test_hypothesis_retains_game_settings_after_snapshot_slot_load() -> None:
    players = [
        managym.PlayerConfig("viewer", {"Forest": 40}),
        managym.PlayerConfig("opponent", {"Mountain": 40}),
    ]
    setup = managym.GameSetup(
        players,
        decklists="closed",
        mana_floats=("usable", "all"),
        mana_payment=("auto", "manual"),
    )
    env = managym.Env(seed=7)
    env.reset(setup)
    branch = env.hypothesize_decklist(
        env.known_decklist(0), managym.Deck({"Island": 40}, {}), seed=5
    )
    vector = managym.VectorEnv(1, seed=9)
    vector.set_observation_layout(
        {
            "rewards": np.zeros(1, dtype=np.float64),
            "terminated": np.zeros(1, dtype=np.uint8),
            "truncated": np.zeros(1, dtype=np.uint8),
        },
        managym.ObservationLayout(),
    )
    vector.reset_all(players)
    vector.load_slots_into_buffers(
        [
            managym.SlotLoad.snapshot(
                0,
                branch.snapshot(),
                managym.RestoreOptions.determinize(viewer=0, seed=3),
            )
        ]
    )
    [current] = vector.current_player_configs()
    assert current.decklists == "closed"
    assert current.mana_floats == ("usable", "all")
    assert current.mana_payment == ("auto", "manual")


@pytest.mark.parametrize("decision_memory", [False, True])
def test_known_decklist_round_trip_and_viewer_scoped_search(
    decision_memory: bool,
) -> None:
    env, observation = _game(decision_memory=decision_memory)
    for _ in range(4):
        known = env.known_decklist(viewer=0)
        if env.current_agent_index() == 0 and known.known_main:
            break
        observation = _play_land(env, observation)
    else:
        pytest.fail("seat 0 never acted after seeing an opponent land")

    assert isinstance(known, managym.KnownDecklist)
    assert (known.viewer, known.opponent) == (0, 1)
    assert (known.main_size, known.sideboard_size) == (40, 2)
    assert known.known_main == {"Mountain": 1}
    assert known.known_sideboard == {}
    assert not known.complete
    assert not hasattr(known, "source_observation")
    known.known_main.clear()
    retained = managym.KnownDecklist.from_dict(known.to_dict())
    assert retained == known
    assert retained.known_main == {"Mountain": 1}

    with pytest.raises(managym.AgentError, match="main needs 1 copy of Mountain"):
        env.hypothesize_decklist(known, managym.Deck({"Island": 40}, {"Swamp": 2}), 5)

    deck = managym.Deck({"Mountain": 1, "Island": 39}, {"Swamp": 2})
    digest = env.state_digest()
    frame = env.semantic_decision_frame_json()
    memory = env.decision_memory_counts()
    assert bool(memory[1][0]) is decision_memory
    branch = env.hypothesize_decklist(known=retained, deck=deck, seed=5)
    assert env.state_digest() == digest
    assert env.decision_memory_counts() == memory
    assert branch.semantic_decision_frame_json() == frame
    assert branch.semantic_viewer_state_hash(0) == env.semantic_viewer_state_hash(0)
    assert branch.decision_memory_counts()[0] == memory[0]
    assert branch.decision_memory_counts()[1] == [0] * len(memory[1])
    assert branch.hand_snapshot(1).cards == {
        "Island": sum(env.hand_snapshot(1).cards.values())
    }

    view = branch.observation_for_player(0)
    assert view.decklists_closed
    assert view.opponent.main_counts is None
    batch = managym.encode_observation_batch([view], managym.ObservationLayout())
    seat_axis, offsets, _ = batch.tables()["decklists"]
    start, opponent_start, end = unpack("=iii", offsets)
    assert seat_axis and start < opponent_start == end
    scores, simulations, _ = branch.flat_mc_scores(
        worlds=1, rollouts=1, seed=1, max_steps=8
    )
    assert simulations == len(scores) == branch.action_count()
    assert branch.rollout_pool(1, 1, 1, max_steps=8).hero_index == 0
    assert branch.possible_world_space_json(0)
    branch.snapshot().restore(managym.RestoreOptions.determinize(viewer=0, seed=3))
    branch.determinize(perspective=0, seed=3)

    for root, viewer in [(env, 0), (branch, 1)]:
        with pytest.raises(managym.AgentError, match="decklist closed"):
            root.determinize(perspective=viewer, seed=3)
        with pytest.raises(managym.AgentError, match="decklist closed"):
            root.hidden_hand_constraints_json(viewer)

    for seat in (0, 1):
        seat_known = branch.known_decklist(seat)
        seat_deck = managym.Deck(
            {"Plains": seat_known.main_size},
            {"Forest": seat_known.sideboard_size},
        )
        with pytest.raises(managym.AgentError, match="already-hypothesized"):
            branch.hypothesize_decklist(seat_known, seat_deck, seed=3)

    _play_land(env, observation)
    with pytest.raises(managym.AgentError, match="stale or inconsistent"):
        env.hypothesize_decklist(known, deck, seed=5)


@pytest.mark.parametrize(
    ("main", "sideboard", "detail"),
    [
        ({"Invented Card": 40}, {"Plains": 2}, "not defined"),
        ({"Goblin Token": 40}, {"Plains": 2}, "token"),
        ({"Mountain": 39}, {"Plains": 2}, "main must have 40 cards"),
        ({"Mountain": 40}, {}, "sideboard must have 2 cards"),
    ],
)
def test_hypothesize_decklist_rejects_invalid_decks(
    main: dict[str, int], sideboard: dict[str, int], detail: str
) -> None:
    env, _ = _game()
    with pytest.raises(managym.AgentError, match=detail) as rejected:
        env.hypothesize_decklist(
            env.known_decklist(0), managym.Deck(main, sideboard), 1
        )
    assert type(rejected.value) is managym.AgentError


def test_known_decklist_requires_reset_and_valid_viewer() -> None:
    unstarted = managym.Env()
    with pytest.raises(managym.AgentError, match="before reset"):
        unstarted.known_decklist(0)
    env, _ = _game()
    for viewer in (-1, 2, 2**100):
        with pytest.raises(managym.AgentError, match="viewer .*out of range"):
            env.known_decklist(viewer)
    known = env.known_decklist(0)
    with pytest.raises(managym.AgentError, match="before reset"):
        unstarted.hypothesize_decklist(known, managym.Deck({"Mountain": 40}), 1)


def test_hypothesize_decklist_requires_the_disclosed_list_on_open_games() -> None:
    env, _ = _game(disclosure="open")
    known = env.known_decklist(0)
    assert known.complete
    assert known.known_main == known.known_sideboard == {}
    with pytest.raises(managym.AgentError, match="differs from the disclosed list"):
        env.hypothesize_decklist(known, managym.Deck({"Island": 40}, {"Plains": 2}), 1)
    branch = env.hypothesize_decklist(
        known, managym.Deck({"Mountain": 40}, {"Plains": 2}), 1
    )
    assert branch.observation_for_player(0).opponent.main_counts is not None


def test_flat_mc_scores_on_a_hypothesis_keeps_revealed_library_offers() -> None:
    env = managym.Env(seed=7)
    observation, _ = env.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("viewer", {"Island": 40}),
                managym.PlayerConfig(
                    "owner",
                    {
                        "Forest": 16,
                        "Plains": 10,
                        "Mountain": 10,
                        "Elemental Teachings": 4,
                    },
                ),
            ],
            decklists="closed",
        )
    )
    keep_opening_hands(env, observation)
    env.scenario_force_card_in_hand(1, "Elemental Teachings")
    for _ in range(5):
        env.scenario_force_battlefield(1, "Forest", ready=True)
    observation = env.scenario_refresh()
    actions = managym.ActionEnum
    for wanted in (
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_CAST_SPELL,
        actions.SELECT_CARD,
        actions.SELECT_CARD,
        actions.SELECT_CARD,
    ):
        index = next(
            i
            for i, offer in enumerate(observation.action_space.actions)
            if offer.action_type == wanted
        )
        observation = env.step(index)[0]

    assert env.current_agent_index() == 0
    assert len(observation.action_space.actions) == 3
    known = env.known_decklist(0)
    main = known.known_main
    main["Swamp"] = known.main_size - sum(main.values())
    for seed in range(8):
        branch = env.hypothesize_decklist(known, managym.Deck(main), seed=seed)
        assert (
            branch.semantic_decision_frame_json() == env.semantic_decision_frame_json()
        )
        scores, simulations, _ = branch.flat_mc_scores(2, 1, 5, max_steps=4)
        assert len(scores) == 3
        assert simulations == 6


def test_hypothesize_decklist_raises_typed_infeasibility_for_foretold_card() -> None:
    env, observation = _game(foretell=True)
    for _ in range(30):
        offers = observation.action_space.actions
        foretell = next(
            (
                i
                for i, a in enumerate(offers)
                if a.description == "Foretell Sozin's Comet"
            ),
            None,
        )
        if foretell is not None:
            env.step(foretell)
            break
        advance = next(
            i
            for i, a in enumerate(offers)
            if a.action_type
            in (
                managym.ActionEnum.PRIORITY_PLAY_LAND,
                managym.ActionEnum.PRIORITY_PASS_PRIORITY,
            )
        )
        observation = env.step(advance)[0]
    else:
        pytest.fail("opponent never foretold a card")

    known = env.known_decklist(0)
    assert "Sozin's Comet" not in known.known_main
    sideboard = {"Plains": 2}
    with pytest.raises(managym.InfeasibleHypothesis, match="no deal") as rejected:
        env.hypothesize_decklist(known, managym.Deck({"Mountain": 40}, sideboard), 1)
    assert isinstance(rejected.value, managym.AgentError)
    assert issubclass(managym.SamplingExhausted, managym.AgentError)
    env.hypothesize_decklist(
        known, managym.Deck({"Mountain": 39, "Sozin's Comet": 1}, sideboard), 1
    )
