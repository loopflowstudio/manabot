"""Standalone paired-deal matchups: candidates against one opponent, resumable.

`head_to_head` seats each candidate against the opponent on every deal, one
Etude match per (candidate, deal) under one `Environment`, and plays them with
`batch_play.play_deals` through `evaluating(..., resume=True)`. A rerun in the
same directory plays only the deals not yet delivered. Scores are read back
from the stored `plays` table, so a resumed call returns every completed deal,
not only those this call played.

Seats are Etude players: checkpoints (`checkpoint_player`, or `local_player`
for a file) or code players (`Code("random")`, `Code("scripted_greedy")`,
`Code("heuristic", config={"version": ...})`).

    uv run --extra evaluation python -m manabot.eval.head_to_head \\
        --candidate a.safetensors --candidate b.safetensors --opponent random \\
        --deal-seed 101 --deal-seed 102 --out .runs/h2h
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path

from etude.checkpoints import CheckpointRef
from etude.eval.query import statsdb
from etude.eval.records import (
    CheckpointPlayer,
    Code,
    Environment,
    Match,
    Player,
    checkpoint_player,
)
from etude.eval.result import Emit
from etude.eval.tournament import evaluating
from etude.records import ArtifactRef
from pydantic import Field, TypeAdapter

from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import scoring_sources
from manabot.infra.identity import StrictModel, file_sha256
from manabot.infra.provenance import source_bundle_sha256
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import AuthoredMatchup, DeckMatchup
from manabot.sim.registration import EvalPrecision, etude_compute_class
import managym

EXPERIMENT = "head-to-head"
ARENA = "head-to-head"
DEFAULT_MATCHUP = AuthoredMatchup(
    pack_key="ur-lessons-vs-gw-allies", role_a="ur_lessons", role_b="gw_allies"
)


class HeadToHeadDeal(StrictModel):
    """A match's conditions: everything that makes its four legs."""

    deal: int = Field(ge=0, lt=2**64)
    matchup: AuthoredMatchup | DeckMatchup
    mirrors: bool = False
    game_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_commands: int = Field(default=10_000, gt=0)
    precision: EvalPrecision = "float32"


@dataclass(frozen=True)
class DealScore:
    """A candidate's legs on one deal, in leg order (1 win, 0.5 draw, 0 loss).

    Legs 0-3 cross the decks with the candidate on the play in even legs;
    legs 4-7, when mirrors are played, are the mirrors.
    """

    candidate: Player
    deal: int
    legs: tuple[float, ...]

    @property
    def score(self) -> float:
        return sum(self.legs) / len(self.legs)


def deal_spec(match: Match) -> PairingSpec:
    conditions = HeadToHeadDeal.model_validate(match.config)
    return PairingSpec(
        matchup=conditions.matchup,
        deal=conditions.deal,
        matchup_mode="all" if conditions.mirrors else "cross",
        game_seconds=conditions.game_seconds,
        arena=ARENA,
        precision=conditions.precision,
        max_commands=conditions.max_commands,
    )


def play_batch(matches: Sequence[Match], emit: Emit) -> None:
    """Etude's callback: play each deal's legs on the vector runner."""
    play_deals(matches, emit, deal_spec)


def local_player(path: Path) -> CheckpointPlayer:
    """Seat a checkpoint file by its bytes."""
    path = path.resolve()
    return checkpoint_player(
        CheckpointRef(
            address=path.as_uri(),
            artifact=ArtifactRef(
                uri=path.as_uri(),
                sha256=file_sha256(path),
                size_bytes=path.stat().st_size,
            ),
        )
    )


def environment(precision: EvalPrecision) -> Environment:
    return Environment(
        name=ARENA,
        files=source_bundle_sha256(scoring_sources()),
        config={
            "heuristic_version": HEURISTIC_VERSION,
            "card_digest": managym.world_identity()["card_digest"],
            "compute_class": etude_compute_class(precision),
        },
    )


def deal_matches(
    candidates: Sequence[Player],
    opponent: Player,
    deals: Sequence[int],
    matchup: AuthoredMatchup | DeckMatchup,
    **conditions: object,
) -> list[Match]:
    matches = []
    for candidate in candidates:
        for deal in deals:
            config = HeadToHeadDeal.model_validate(
                {"deal": deal, "matchup": matchup, **conditions}
            )
            matches.append(
                Match(
                    players=(candidate, opponent),
                    config=config.model_dump(mode="json"),
                )
            )
    return matches


def head_to_head(
    directory: Path,
    candidates: Sequence[Player],
    opponent: Player,
    deals: Sequence[int],
    matchup: AuthoredMatchup | DeckMatchup = DEFAULT_MATCHUP,
    *,
    mirrors: bool = False,
    game_seconds: float = 120,
    max_commands: int = 10_000,
    precision: EvalPrecision = "float32",
    workers: int | None = None,
) -> list[DealScore]:
    """Play every undelivered (candidate, deal) and return each deal's legs.

    A deal is delivered once every leg stored in `directory` under this
    environment has a score; delivered deals are read back, never replayed,
    whatever list of deals the earlier call named. A deal with an invalid leg
    (failure, truncation, replay mismatch) is played again under its key, and
    is left out of the result if it is still invalid; callers that need every
    deal check the count. A match that fails outright raises Etude's
    `match_failed` and is retried on the next call.
    """
    if len(set(deals)) != len(deals):
        raise ValueError("deals must be unique")
    env = environment(precision)
    matches = deal_matches(
        candidates,
        opponent,
        deals,
        matchup,
        mirrors=mirrors,
        game_seconds=game_seconds,
        max_commands=max_commands,
        precision=precision,
    )
    legs = {match.key: deal_spec(match).legs for match in matches}
    delivered = scored_legs(directory, env, matches, legs)
    missing = [match for match in matches if match.key not in delivered]
    if missing:
        with evaluating(
            env,
            experiment=EXPERIMENT,
            matches=missing,
            directory=directory,
            resume=True,
        ) as active:
            active.play_batch(play_batch, workers=workers)
        delivered = scored_legs(directory, env, matches, legs)
    return [
        DealScore(
            candidate=match.players[0],
            deal=HeadToHeadDeal.model_validate(match.config).deal,
            legs=delivered[match.key],
        )
        for match in matches
        if match.key in delivered
    ]


def scored_legs(
    directory: Path,
    env: Environment,
    matches: Sequence[Match],
    legs: dict[str, int],
) -> dict[str, tuple[float, ...]]:
    """The candidate's leg scores by match key, for deals whose every leg scored."""
    stored = stored_legs(directory, env, matches)
    delivered = {}
    for key, count in legs.items():
        values = [stored.get(key, {}).get(index) for index in range(count)]
        if len(stored.get(key, {})) == count and None not in values:
            delivered[key] = tuple(value for value in values if value is not None)
    return delivered


def stored_legs(
    directory: Path, env: Environment, matches: Sequence[Match]
) -> dict[str, dict[int, float | None]]:
    """The candidate's stored leg scores by match key; None marks an invalid leg."""
    if not directory.exists():
        return {}
    with statsdb(EXPERIMENT, directory) as db:
        if not db.execute(
            "select count(*) from information_schema.tables where table_name = 'plays'"
        ).fetchone()[0]:
            return {}
        rows = db.execute(
            """
            select p.match, p.game, case when p.valid then p.score end
            from plays p join matches m on p.run = m.run and p.match = m.match
              join runs r on r.run = m.run
            where r.environment = $environment and m.newest = 1 and p.seat = 0
              and p.match in (select unnest($keys::varchar[]))
            """,
            {"environment": env.identity, "keys": [match.key for match in matches]},
        ).fetchall()
    legs: dict[str, dict[int, float | None]] = {}
    for key, game, score in rows:
        legs.setdefault(key, {})[int(game)] = None if score is None else float(score)
    return legs


# ---- CLI ---------------------------------------------------------------------


def seat(value: str) -> Player:
    """A checkpoint path, or a code player's name."""
    if value == "heuristic":
        return Code(
            name="heuristic",
            source=heuristic_source_paths(),
            config={"version": HEURISTIC_VERSION},
        )
    if value in ("random", "scripted_greedy"):
        return Code(name=value)
    path = Path(value).expanduser()
    if not path.is_file():
        raise ValueError(
            f"{value!r} is neither a checkpoint file nor a code player "
            "(heuristic, random, scripted_greedy)"
        )
    return local_player(path)


def read_matchup(value: str) -> AuthoredMatchup | DeckMatchup:
    return TypeAdapter(AuthoredMatchup | DeckMatchup).validate_json(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--opponent", default="heuristic")
    parser.add_argument(
        "--deal-seed", type=int, action="append", required=True, dest="deals"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matchup", type=read_matchup, default=DEFAULT_MATCHUP)
    parser.add_argument("--include-mirrors", action="store_true")
    parser.add_argument("--game-seconds", type=float, default=120)
    parser.add_argument("--max-commands", type=int, default=10_000)
    parser.add_argument(
        "--precision", choices=("float32", "bf16", "tf32"), default="float32"
    )
    parser.add_argument("--device", choices=("cuda", "mlx", "mps", "cpu"))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    if args.device is not None:
        # Read by `select_device` in this process and Etude's worker children.
        os.environ["MANABOT_EVAL_DEVICE"] = args.device
    if len(set(args.deals)) != len(args.deals):
        parser.error("--deal-seed values must be unique")
    try:
        candidates = [seat(value) for value in args.candidate]
        opponent = seat(args.opponent)
    except ValueError as error:
        parser.error(str(error))
    scores = head_to_head(
        args.out,
        candidates,
        opponent,
        tuple(args.deals),
        args.matchup,
        mirrors=args.include_mirrors,
        game_seconds=args.game_seconds,
        max_commands=args.max_commands,
        precision=args.precision,
        workers=args.workers,
    )
    for value, candidate in zip(args.candidate, candidates, strict=True):
        mine = [score.score for score in scores if score.candidate == candidate]
        mean = f"{sum(mine) / len(mine):.3f}" if mine else "unavailable"
        print(f"{value}: {len(mine)}/{len(args.deals)} deals, score {mean}")
    print(f"evidence: {args.out}")
    return 0 if len(scores) == len(candidates) * len(args.deals) else 1


if __name__ == "__main__":
    raise SystemExit(main())
