"""Read and resample complete four-leg deal scores."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from manabot.eval.results import RateInterval

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


def done_deal_scores(
    db: DuckDBPyConnection, scheduled: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], float | None]:
    """Return done (run, match) deliveries, with None for unscorable deals."""
    if not scheduled:
        return {}
    runs, keys = zip(*scheduled, strict=True)
    has_plays = db.execute("""
        select count(*) from information_schema.columns
        where table_schema = 'main' and table_name = 'plays'
          and column_name in ('run', 'match', 'seat', 'game', 'valid', 'score')
    """).fetchone() == (6,)
    # 'valid' on these play rows includes replay verification. The other seat
    # describes the same game with the opposite score, not an additional leg.
    join = "left join plays p on p.run = m.run and p.match = m.match and p.seat = 0"
    score = """
        case when count(*) = 4 and count(distinct p.game) filter (
            where p.game between 0 and 3 and p.valid and p.score in (0, 0.5, 1)
        ) = 4 then avg(p.score) end
    """
    return {
        (run, match): value
        for run, match, value in db.execute(
            f"""
            with held as (select unnest($runs::varchar[]) as run, unnest($keys::varchar[]) as match)
            select m.run, m.match, {score if has_plays else "null"}
            from held join matches m using (run, match)
            {join if has_plays else ""}
            where m.state = 'done'
            group by m.run, m.match
            """,
            {"runs": list(runs), "keys": list(keys)},
        ).fetchall()
    }


def stratified_mean_interval(strata: Sequence[Sequence[float]]) -> RateInterval | None:
    """Equal-weight the strata, resampling whole deals within each one.

    For paired contrasts, form the difference for each deal before calling.
    An empty required stratum means the requested pooled estimate is absent.
    """
    if not strata or any(not len(stratum) for stratum in strata):
        return None
    rng = np.random.default_rng(0)
    draws = np.zeros(2000)
    means = []
    for stratum in strata:
        values = np.asarray(stratum, dtype=np.float64)
        indices = rng.integers(len(values), size=(len(draws), len(values)))
        draws += values[indices].mean(axis=1)
        means.append(values.mean())
    lower, upper = np.quantile(draws / len(strata), [0.025, 0.975])
    return RateInterval(mean=float(np.mean(means)), lower=lower, upper=upper)
