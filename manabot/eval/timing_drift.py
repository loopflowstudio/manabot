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
    blank_decision_memory,
    checked_logits,
    checkpoint_sampler,
    resident_policies,
)
from manabot.eval.pairing import PairingSpec
from manabot.eval.policy_games import DecisionWave, PolicyGame, play_policy_games
from manabot.eval.tla_trophy_deals import Deal, filtered_pool_pairing
from manabot.infra.provenance import process_fingerprints
from manabot.policy.cast_timing import CAST_TIMING_BUCKETS, cast_opportunities
from manabot.policy.game_input import PolicyRows, decision_settings
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.recipes.tla_trophy_pools import read_playable_pools
from manabot.scene.rows import SceneSpace
from manabot.sim.registration import EvalPrecision
import managym


class TimingDeal(Deal):
    """Positions in a digest-verified playable held-out corpus."""

    corpus: str
    corpus_sha256: str
    input_name: str
    precision: EvalPrecision


def timing_pairing(deal: TimingDeal) -> PairingSpec:
    inputs = os.environ.get("ETUDE_INPUTS_DIR")
    path = Path(inputs) / deal.input_name if inputs else ROOT / deal.corpus
    pools = read_playable_pools(path, deal.corpus_sha256, "held_out")
    if not (0 <= deal.first < len(pools) and 0 <= deal.second < len(pools)):
        raise ValueError(f"timing deal positions outside {len(pools)} playable pools")
    return filtered_pool_pairing(
        deal,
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
    space = parent_inputs.space
    if type(space) is not type(fork_inputs.space):
        raise ValueError("timing drift requires matching policy input families")
    if (
        isinstance(space, SceneSpace)
        and isinstance(fork_inputs.space, SceneSpace)
        and space.card_frames != fork_inputs.space.card_frames
    ):
        raise ValueError("timing drift requires matching Scene card_frames layouts")
    parent_forward = policies.forward(parent.checkpoint, spec.precision)
    fork_forward = policies.forward(
        fork.checkpoint,
        spec.precision,
        active={(parent_inputs.sha256, spec.precision)},
    )
    parent_sampler = checkpoint_sampler(parent, parent_forward)
    blank_fork_memory = blank_decision_memory(fork)

    def prepare_parent(rows: PolicyRows) -> Prepared[np.ndarray]:
        observations: PolicyRows = (
            rows.batch.blank_decision_memory()
            if parent_sampler.blank_decision_memory
            and isinstance(rows, ObservationSelection)
            else rows
        )
        return parent_forward.prepare(observations)

    totals = np.zeros((len(CAST_TIMING_BUCKETS), 4), dtype=np.float64)

    def visit(_vector: managym.VectorEnv, wave: DecisionWave) -> None:
        choices = list(cast_opportunities(wave.rows))
        if not choices:
            return
        selected = np.array([choice.row for choice in choices])
        buckets = np.array([choice.bucket for choice in choices])
        rows = wave.rows.select(selected)
        observations: PolicyRows = (
            rows.batch.blank_decision_memory()
            if blank_fork_memory and isinstance(rows, ObservationSelection)
            else rows
        )
        prepared = fork_forward.prepare(observations)
        legal = wave.legal[selected]
        if not np.array_equal(legal, prepared.legal):
            raise ValueError("fork and parent must score the same legal action prefix")
        casts = np.zeros_like(legal)
        for mask, choice in zip(casts, choices, strict=True):
            mask[: len(choice.casts)] = choice.casts
        drift = timing_divergences(
            wave.logits[selected],
            checked_logits(fork_forward(prepared), prepared),
            legal,
            casts,
        )
        for i, bucket in enumerate(CAST_TIMING_BUCKETS):
            mask = buckets == bucket
            totals[i] += (
                mask.sum(),
                drift.fork_parent[mask].sum(),
                drift.parent_fork[mask].sum(),
                drift.cast_probability_delta[mask].sum(),
            )

    settings = decision_settings(space)
    starts = []
    for leg in spec.leg_numbers:
        match = spec.matchup.match(leg).model_copy(
            update={
                "mana_floats": (settings.mana_floats,) * 2,
                "mana_payment": (settings.mana_payment,) * 2,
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
        prepare_parent,
        lambda inputs: (parent_forward(inputs), None),
        visit,
        max_steps=spec.max_commands,
        sample=parent_sampler.sample,
    )
    failures = [outcome.failure for outcome in results if outcome.failure]
    if failures:
        raise ValueError(f"fixed timing games failed: {', '.join(failures)}")

    row: dict[str, int | float] = {"seat": 0}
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
