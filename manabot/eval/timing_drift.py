"""Compare a fork with its parent on fixed parent self-play timing rows.

Only the parent drives the games. Each policy prepares the same acting-viewer
rows using its own checkpoint bindings and the declared evaluation precision.
"""

from dataclasses import dataclass
import os
from pathlib import Path

from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result
import numpy as np

from manabot.data import ROOT
from manabot.env.match import Match as EnvMatch
from manabot.eval.agent_loader import select_device
from manabot.eval.agents import (
    PolicyCache,
    checked_logits,
    checkpoint_sampler,
    prepare_batch,
    resident_policies,
)
from manabot.eval.pairing import PairingSpec
from manabot.eval.policy_games import DecisionWave, PolicyGame, play_policy_games
from manabot.eval.tla_trophy_deals import Deal, filtered_pool_pairing
from manabot.infra.identity import StrictModel
from manabot.infra.provenance import process_fingerprints
from manabot.policy.cast_timing import CAST_TIMING_BUCKETS, cast_timing_rows
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.recipes.tla_trophy_pools import read_playable_pools
from manabot.sim.registration import EvalPrecision
import managym
from managym.enums import ActionEnum


class TimingDeal(StrictModel):
    """Positions in a digest-verified playable held-out corpus."""

    corpus: str
    corpus_sha256: str
    input_name: str
    first: int
    second: int
    seed: int
    precision: EvalPrecision


def timing_pairing(deal: TimingDeal) -> PairingSpec:
    inputs = os.environ.get("ETUDE_INPUTS_DIR")
    path = Path(inputs) / deal.input_name if inputs else ROOT / deal.corpus
    pools = read_playable_pools(path, deal.corpus_sha256, "held_out")
    if not (0 <= deal.first < len(pools) and 0 <= deal.second < len(pools)):
        raise ValueError(f"timing deal positions outside {len(pools)} playable pools")
    return filtered_pool_pairing(
        Deal(
            first=deal.first,
            second=deal.second,
            seed=deal.seed,
            precision=deal.precision,
        ),
        pools,
        deal.corpus_sha256,
        arena="credit-assignment-timing",
    )


@dataclass(frozen=True)
class Drift:
    fork_parent: np.ndarray
    parent_fork: np.ndarray
    cast_probability_delta: np.ndarray


def timing_divergences(
    parent_logits: np.ndarray,
    fork_logits: np.ndarray,
    legal: np.ndarray,
    casts: np.ndarray,
) -> Drift:
    """Per-row directional KL in nats and fork-minus-parent cast mass."""

    def log_probabilities(logits: np.ndarray) -> np.ndarray:
        masked = np.where(legal, logits, -np.inf).astype(np.float64)
        shifted = masked - masked.max(axis=-1, keepdims=True)
        normalized = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        return np.where(legal, normalized, 0.0)

    parent = log_probabilities(parent_logits)
    fork = log_probabilities(fork_logits)
    difference = fork - parent
    parent_p = np.exp(parent) * legal
    fork_p = np.exp(fork) * legal
    return Drift(
        (fork_p * difference).sum(axis=-1),
        (parent_p * -difference).sum(axis=-1),
        ((fork_p - parent_p) * casts).sum(axis=-1),
    )


def timing_drift(
    parent: CheckpointPlayer,
    fork: CheckpointPlayer,
    spec: PairingSpec,
    policies: PolicyCache,
) -> dict[str, str | int | float]:
    """Score the four fixed legs of one deal and retain row counts for pooling."""
    parent_inputs = policies.read(parent.checkpoint)
    fork_inputs = policies.read(fork.checkpoint)
    parent_forward = policies.forward(parent.checkpoint, spec.precision)
    fork_forward = policies.forward(
        fork.checkpoint,
        spec.precision,
        active={(parent_inputs.sha256, spec.precision)},
    )
    parent_sampler = checkpoint_sampler(parent, parent_forward)
    fork_sampler = checkpoint_sampler(fork, fork_forward)
    space = parent_inputs.space

    def prepare_parent(rows: ObservationSelection) -> Prepared[np.ndarray]:
        observations = (
            rows.batch.blank_decision_memory()
            if parent_sampler.blank_decision_memory
            else rows
        )
        return prepare_batch(observations, parent_inputs.spec)

    totals = np.zeros((len(CAST_TIMING_BUCKETS), 4), dtype=np.float64)

    def visit(_vector: managym.VectorEnv, wave: DecisionWave) -> None:
        buckets = np.asarray(
            cast_timing_rows(wave.rows, np.arange(len(wave.slots))), dtype=object
        )
        selected = np.flatnonzero(np.isin(buckets, CAST_TIMING_BUCKETS))
        if not len(selected):
            return
        rows = wave.rows.select(selected)
        observations = (
            rows.batch.blank_decision_memory()
            if fork_sampler.blank_decision_memory
            else rows
        )
        prepared = prepare_batch(observations, fork_inputs.spec)
        legal = wave.legal[selected]
        if not np.array_equal(legal, prepared.legal):
            raise ValueError("fork and parent must score the same legal action prefix")
        drift = timing_divergences(
            wave.logits[selected],
            checked_logits(fork_forward(prepared), prepared),
            legal,
            wave.offers(ActionEnum.PRIORITY_CAST_SPELL)[selected],
        )
        for i, bucket in enumerate(CAST_TIMING_BUCKETS):
            mask = buckets[selected] == bucket
            totals[i] += (
                mask.sum(),
                drift.fork_parent[mask].sum(),
                drift.parent_fork[mask].sum(),
                drift.cast_probability_delta[mask].sum(),
            )

    starts = []
    for leg in range(spec.legs):
        match = spec.matchup.match(leg).model_copy(
            update={
                "mana_floats": (space.config.mana_floats,) * 2,
                "mana_payment": (space.config.mana_payment,) * 2,
            }
        )
        parent_inputs.admit(match, allow_deck_repetition=True)
        fork_inputs.admit(match, allow_deck_repetition=True)
        starts.append(PolicyGame(EnvMatch(match).to_rust(), spec.deal))
    # Sampling randomness is tied to the deal and leg, never to the scored fork.
    seeds = (
        np.random.default_rng(spec.deal).bit_generator.random_raw(len(starts)).tolist()
    )
    results = play_policy_games(
        space,
        starts,
        seeds,
        parent_sampler,
        prepare_parent,
        visit,
        max_steps=spec.max_commands,
    )
    failures = [outcome.failure for outcome in results if outcome.failure]
    if failures:
        raise ValueError(f"fixed timing games failed: {', '.join(failures)}")

    row: dict[str, str | int | float] = {"group": "all"}
    for bucket, (count, fwd, reverse, delta) in zip(
        CAST_TIMING_BUCKETS, totals, strict=True
    ):
        row[f"{bucket}_rows"] = int(count)
        row[f"{bucket}_kl_sum"] = float(fwd)
        row[f"{bucket}_reverse_kl_sum"] = float(reverse)
        row[f"{bucket}_cast_delta_sum"] = float(delta)
    return row


def play(match: Match[TimingDeal]) -> Result:
    """Etude seats the scored fork first and the fixed parent second."""
    if len(match.players) != 2:
        raise ValueError("timing drift requires a fork and parent checkpoint")
    fork, parent = match.players
    if not isinstance(fork, CheckpointPlayer) or not isinstance(
        parent, CheckpointPlayer
    ):
        raise ValueError("timing drift requires a fork and parent checkpoint")
    target = select_device()
    row = timing_drift(
        parent,
        fork,
        timing_pairing(TimingDeal.model_validate(match.config)),
        resident_policies(target),
    )
    return Result(
        tables={"timing_kl": [row]},
        execution={
            **process_fingerprints(),
            "backend": "mlx" if target == "mlx" else "torch",
            "device": "mps" if target == "mlx" else target,
        },
    )
