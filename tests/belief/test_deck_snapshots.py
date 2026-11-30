from pathlib import Path

from experiments.deck_belief import heuristic_snapshot_players, snapshot_pairs
from manabot.belief.deck_data import (
    DeckSnapshotPair,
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
    result = collect_deck_snapshots([pair], heuristic_snapshot_players, seed=0)
    replay = collect_deck_snapshots([pair], heuristic_snapshot_players, seed=0)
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

    capped = collect_deck_snapshots(
        [pair], heuristic_snapshot_players, seed=0, max_steps=1
    )
    assert capped.capped == 1
    assert capped.snapshots == ()


def test_odd_target_gets_its_own_game_in_the_same_split() -> None:
    pools = [
        Pool(id=str(i), cards={}, human_build={name: 40}, split="train")
        for i, name in enumerate(("Mountain", "Island", "Plains"))
    ]
    pairs = snapshot_pairs(pools)
    assert [pair.pool_ids for pair in pairs] == [("0", "1"), ("2", "0")]
    result = collect_deck_snapshots(pairs, heuristic_snapshot_players, seed=7)
    assert result.errors == result.capped == 0
    assert {row.target_pool_id for row in result.snapshots} == {"0", "1", "2"}
    assert {
        (row.viewer_pool_id, row.target_pool_id)
        for row in result.snapshots
        if row.seed == 8
    } == {("0", "2")}
