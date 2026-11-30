from collections.abc import Sequence
from pathlib import Path

import pytest

from experiments.deck_belief import HeuristicSnapshotPolicy, snapshot_pairs
from manabot.belief import deck_data
from manabot.belief.deck_data import (
    DeckSnapshotPair,
    DeckSnapshotRoot,
    collect_deck_snapshots,
    read_deck_snapshots,
    write_deck_snapshots,
)
from manabot.pools import Pool
import managym


def test_closed_snapshots_keep_both_viewers_and_proven_sideboard(
    tmp_path: Path,
) -> None:
    players = (
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", "ur_lessons"),
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", "gw_allies"),
    )
    pair = DeckSnapshotPair(("lessons", "allies"), players)
    result = collect_deck_snapshots([pair], HeuristicSnapshotPolicy(), seed=0)
    replay = collect_deck_snapshots([pair], HeuristicSnapshotPolicy(), seed=0)
    assert result.games == 1
    assert result.errors == result.capped == 0
    assert result.snapshots == replay.snapshots
    assert {row.viewer_seat for row in result.snapshots} == {0, 1}
    assert any(row.known_sideboard for row in result.snapshots)
    distinct: set[tuple[int, frozenset, frozenset, int]] = set()
    for row in result.snapshots:
        target = 1 - row.viewer_seat
        assert row.target_pool_id == pair.pool_ids[target]
        assert row.viewer_pool_id == pair.pool_ids[row.viewer_seat]
        deck = players[target].deck
        assert all(deck.main.get(card, 0) >= n for card, n in row.known_main.items())
        assert all(
            deck.sideboard.get(card, 0) >= n for card, n in row.known_sideboard.items()
        )
        distinct.add(
            (
                row.viewer_seat,
                frozenset(row.known_main.items()),
                frozenset(row.known_sideboard.items()),
                row.hidden_exile,
            )
        )
    assert len(distinct) == len(result.snapshots)

    path = tmp_path / "snapshots.jsonl.gz"
    write_deck_snapshots(path, result.snapshots)
    first = path.read_bytes()
    write_deck_snapshots(path, replay.snapshots)
    assert path.read_bytes() == first
    assert tuple(read_deck_snapshots(path)) == result.snapshots

    roots: list[DeckSnapshotRoot] = []
    capped = collect_deck_snapshots(
        [pair],
        HeuristicSnapshotPolicy(),
        seed=0,
        max_steps=1,
        root_bands=(0,),
        inspect=roots.append,
    )
    assert capped.capped == 1
    assert capped.snapshots == ()
    assert roots == []


def test_odd_target_reads_only_its_own_evidence_in_the_same_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pools = [
        Pool(id=str(i), cards={}, human_build={name: 40}, split="train")
        for i, name in enumerate(("Mountain", "Island", "Plains"))
    ]
    pairs = snapshot_pairs(pools)
    assert [pair.pool_ids for pair in pairs] == [("0", "1"), ("2", "0")]
    policy = HeuristicSnapshotPolicy()
    known_decklist = managym.Env.known_decklist
    readers: dict[int, set[int]] = {0: set(), 1: set()}
    game_index = 0

    def reset(index: int) -> None:
        nonlocal game_index
        game_index = index
        policy.reset()

    def record_read(env: managym.Env, viewer: int) -> managym.KnownDecklist:
        readers[game_index].add(viewer)
        return known_decklist(env, viewer)

    monkeypatch.setattr(managym.Env, "known_decklist", record_read)
    result = collect_deck_snapshots(pairs, policy, seed=7, check=reset)
    assert result.errors == result.capped == 0
    assert readers == {0: {0, 1}, 1: {1}}
    assert {row.target_pool_id for row in result.snapshots} == {"0", "1", "2"}
    assert {
        (row.viewer_pool_id, row.target_pool_id)
        for row in result.snapshots
        if row.seed == 8
    } == {("0", "2")}


def test_batched_snapshots_keep_pair_order_and_inspect_only_in_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    players = (
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", "ur_lessons"),
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", "gw_allies"),
    )
    pairs = [
        DeckSnapshotPair((f"lessons-{i}", f"allies-{i}"), players) for i in range(2)
    ]
    heuristic = managym.Heuristic(max_actions=64)

    def stateless_policy(obs: Sequence[managym.Observation]) -> list[int]:
        actions = []
        for row in obs:
            heuristic.reset()
            actions.append(heuristic.select_action(row))
        return actions

    expected = collect_deck_snapshots(pairs, stateless_policy, seed=2)
    roots: list[DeckSnapshotRoot] = []
    clock = 1.0

    def now() -> float:
        return clock

    def inspect(root: DeckSnapshotRoot) -> None:
        nonlocal clock
        clock += 50.0
        roots.append(root)

    monkeypatch.setattr(deck_data, "perf_counter", now)
    result = collect_deck_snapshots(
        pairs,
        stateless_policy,
        seed=2,
        batch_size=2,
        root_bands=(4, 12, 20),
        inspect=inspect,
    )
    assert result.snapshots == expected.snapshots
    assert result.errors == result.capped == 0
    assert result.seconds == 0.0
    assert roots
    assert result.inspection_seconds == 50.0 * len(roots)
    assert any(not row.known_main for row in result.snapshots)
    for row, saved in roots:
        assert sum(row.known_main.values()) >= 4
        engine = saved.restore()
        known = engine.known_decklist(row.viewer_seat)
        assert engine.current_agent_index() == row.viewer_seat
        assert known.known_main == row.known_main
        assert known.known_sideboard == row.known_sideboard


@pytest.mark.parametrize("bands", [(4, 4), (12, 4)])
def test_snapshot_collection_rejects_nonincreasing_bands(
    bands: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        collect_deck_snapshots([], HeuristicSnapshotPolicy(), seed=0, root_bands=bands)
