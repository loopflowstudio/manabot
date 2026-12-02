"""Measure public fact exports on the frontier deals and the long curated game.

From the repository root, run PYTHONPATH=. uv run --no-sync python scratch/public_fact_census.py
with the checkout's rebuilt native extension. Games use seeded legal-action
sampling. Paired capture-off runs verify the action trace and terminal digest.
"""

import ast
from collections import Counter
import json
from pathlib import Path
import random
import statistics
from time import perf_counter

from manabot.verify.text_observation import keep_opening_hands
import managym
import managym._managym as native

GROUPS = (
    "play_land",
    "stack",
    "declare_attackers",
    "declare_blockers",
    "choice",
    "pass_run",
)


def frontier_deals() -> list[tuple[int, int, int]]:
    tree = ast.parse(Path("experiments/tla_frontier.py").read_text())
    protocol = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "PROTOCOL"
            for target in node.targets
        )
    )
    assert isinstance(protocol, ast.Call)
    pairs = next(
        keyword.value for keyword in protocol.keywords if keyword.arg == "pairs"
    )
    assert isinstance(pairs, ast.Tuple)
    deals = []
    for pair in pairs.elts:
        assert isinstance(pair, ast.Call)
        values = {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in pair.keywords
        }
        deals.append((values["first"], values["second"], values["deal"]))
    return deals


def play(
    players: list[managym.PlayerConfig],
    seed: int,
    action_seed: int,
    limit: int,
    capture: bool,
    *,
    legacy_memory: bool = False,
) -> tuple[managym.Env, list[int], float]:
    env = managym.Env(seed=seed, decision_memory=legacy_memory)
    obs, _ = env.reset(managym.GameSetup(players, decklists="open"))
    if capture:
        native._enable_public_facts(env)
    keep_opening_hands(env, obs)
    rng = random.Random(action_seed)
    actions = []
    started = perf_counter()
    for _ in range(limit):
        action = rng.randrange(env.action_count())
        actions.append(action)
        _, _, done, truncated, _ = env.step(action)
        if done or truncated:
            break
    return env, actions, perf_counter() - started


def measure(
    players: list[managym.PlayerConfig],
    seed: int,
    action_seed: int,
    *,
    limit: int = 2_000,
    legacy_memory: bool = False,
    capture_first: bool = False,
) -> dict[str, int | float]:
    runs = {
        capture: play(
            players, seed, action_seed, limit, capture, legacy_memory=legacy_memory
        )
        for capture in (capture_first, not capture_first)
    }
    plain, plain_actions, plain_elapsed = runs[False]
    env, actions, elapsed = runs[True]
    assert plain_actions == actions and plain.state_digest() == env.state_digest()
    started = perf_counter()
    result = native._public_groups(
        env,
        managym.ObservationLayout(
            limits=managym.ObservationLimits(
                cards_per_player=128, permanents_per_player=96, actions=64
            ),
            focus_objects=2,
        ),
        0,
        since=0,
    )
    export_elapsed = perf_counter() - started
    boards = result["boards"]
    headers = result["group_header"]
    stored_boards = max(headers["board"], default=-1) + 1
    assert boards.batch_size == stored_boards + 1
    finished = env.is_game_over()
    assert result["game_over"] == finished
    assert result["won"] == (env.winner_index() == 0)
    assert not (finished and headers["kind"]) or result["tail_closed"]
    assert all(
        choice == 0
        for kind, choice in zip(headers["kind"], headers["choice"], strict=True)
        if kind == 2
    )
    size = sum(
        len(offsets) + len(values) for _, offsets, values in boards.tables().values()
    )
    groups = Counter(headers["kind"])
    offsets = result["role_offsets"]
    objects = result["roles"]["object"]
    assert all(coordinate > 0 for coordinate in objects)
    return {
        "steps": len(actions),
        "finished": int(finished),
        "facts": result["cursor"],
        "stored_boards": stored_boards,
        "exported_boards": boards.batch_size,
        "groups": sum(groups.values()),
        **{name: groups[kind] for kind, name in enumerate(GROUPS, 1)},
        "passes": len(result["passes"]["step"]),
        "roles": len(objects),
        "max_roles_per_group": max(
            end - start for start, end in zip(offsets, offsets[1:])
        ),
        "packed_bytes": size,
        "packed_bytes_per_step": size / len(actions),
        "plain_step_us": 1e6 * plain_elapsed / len(actions),
        "capture_step_us": 1e6 * elapsed / len(actions),
        "export_us_per_step": 1e6 * export_elapsed / len(actions),
        "capture_and_export_us_per_step": 1e6
        * (elapsed - plain_elapsed + export_elapsed)
        / len(actions),
    }


def main() -> None:
    corpus = json.loads(
        Path("experiments/regimes/tla-frontier-c5fba4-w64.json").read_text()
    )["deck_source"]["decks"]
    games = []
    for first, second, seed in frontier_deals():
        for leg, order in enumerate(
            ((first, second), (second, first), (first, second), (second, first))
        ):
            players = [
                managym.PlayerConfig(
                    str(index), corpus[index]["decklist"], corpus[index]["sideboard"]
                )
                for index in order
            ]
            try:
                games.append(
                    {
                        "deal": seed,
                        "leg": leg,
                        **measure(
                            players, seed, seed * 10 + leg, capture_first=bool(leg % 2)
                        ),
                    }
                )
            except ValueError as error:
                raise ValueError(f"frontier deal {seed}, leg {leg}: {error}") from error
    distribution = {}
    for key in games[0]:
        if key in {"deal", "leg"}:
            continue
        values = [game[key] for game in games]
        percentiles = statistics.quantiles(values, n=100, method="inclusive")
        distribution[key] = [
            statistics.median(values),
            percentiles[89],
            percentiles[98],
            max(values),
        ]
    manifest = Path(
        "managym/academy/packs/tla-ur-lessons-vs-gw-allies/v2/manifest.json"
    )
    matchup = json.loads(manifest.read_text())["matchup"]
    curated = measure(
        [
            managym.PlayerConfig(role, matchup[role]["cards"])
            for role in ("hero", "villain")
        ],
        14,
        14,
        limit=600,
        legacy_memory=True,
    )
    print(
        json.dumps(
            {
                "games": len(games),
                "capped": sum(not game["finished"] for game in games),
                "frontier_counts": [
                    {
                        key: game[key]
                        for key in (
                            "deal",
                            "leg",
                            "facts",
                            "groups",
                            "stored_boards",
                            "exported_boards",
                        )
                    }
                    for game in games
                ],
                "median_p90_p99_max": distribution,
                "curated": curated,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
