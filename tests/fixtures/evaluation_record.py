"""One evaluation game recorded by the vector runner, for replay and import tests.

Plays leg 0 of a code-player deal through `play_pairings` with game logs kept,
so the file is exactly what a launched evaluation retains under
`<out>/arena/<match key>/failures/<deal>.<leg>.jsonl`.
"""

from dataclasses import replace
from pathlib import Path

from etude.eval.records import Code, Match
from etude.eval.result import Result

from manabot.eval import agents, head_to_head as h2h
from manabot.eval.pairing import leg_directory
from manabot.eval.vector import play_pairings


def evaluation_record(directory: Path, *, deal: int = 777) -> Path:
    """Play `scripted_greedy` against `random` once and return the record file."""
    (deal_match,) = h2h.deal_matches(
        [Code(name="scripted_greedy")],
        Code(name="random"),
        (deal,),
        h2h.DEFAULT_MATCHUP,
        game_seconds=60,
    )
    match = Match(
        players=deal_match.players, config=deal_match.config, games=1, index=None
    )
    spec = replace(h2h.deal_spec(match), keep_game_logs=True, leg_indices=(0,))
    ((_, result),) = play_pairings(
        [(match, spec)],
        policies=agents.resident_policies("cpu"),
        output_dir=directory,
    )
    if not isinstance(result, Result):
        raise result
    return leg_directory(match, spec, directory) / f"{deal}.0.jsonl"
