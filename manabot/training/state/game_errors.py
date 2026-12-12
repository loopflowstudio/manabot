"""Settled game accounting and immutable private gameplay failure inputs.

GameErrorPolicy declares prospective tolerance. `settle` returns the state
after one more settled attempt. A ledger is an append-only JSONL file named by
`GameErrorLedger`: `open_ledger` reads earlier attempts' ledgers into a state
and creates this attempt's file, and `append_attempt` fsyncs a receipt before
counting it, independently of saved learner state, so an interrupted update
cannot erase its error allowance. Non-completed receipts identify the engine
build bound when the ledger opened. Games cut off by the run itself (allocation
deadline, wall allowance, cancellation) are retained as abandoned attempts; they
are not game errors and never enter the error window. The replay CLI executes
only retained actions; it never samples a policy, trains, submits a job or
overwrites failure evidence.
"""

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import islice
import json
import os
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from manabot.env.decision_settings import DecisionSettings
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import MatchConfig, ObservationConfig
from manabot.scene.rows import SceneSpace
import managym
from managym.recording import Intervention, read_record, runtime_identities
from managym.replay import (
    ReplayAgreement,
    apply_boundary,
    check_replay_runtime,
    interventions_by_offset,
    matches_retained_error,
    replay_failure_inputs,
    run_bounded_replay,
)

__all__ = [
    "GameErrorPolicy",
    "GameAttempt",
    "GameErrorState",
    "GameErrorLimit",
    "GameOutcome",
    "settle",
]

GameOutcome = Literal[
    "completed",
    "engine_error",
    "resource_limit",
    "unreadable",
    "truncated",
    "action_limit",
    "deadline",
    "abandoned",
]
# Run-level interruptions: the game did not fail, the run stopped playing it.
# "deadline" is a deadline or wall allowance; "abandoned" any other run stop.
_RUN_INTERRUPTIONS: frozenset[GameOutcome] = frozenset({"deadline", "abandoned"})


class GameErrorPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    threshold: float = Field(default=0.1, ge=0, lt=1)
    window: int = Field(default=100, ge=1, le=100_000)
    warmup: int = Field(default=100, ge=1)
    max_game_actions: int = Field(default=40_000, ge=1, le=1_000_000)
    recover_capacity: bool = Field(default=False, exclude_if=lambda value: not value)
    unreadable_threshold: float = Field(
        default=0, ge=0, lt=1, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def bounded_warmup(self) -> "GameErrorPolicy":
        if self.warmup > self.window:
            raise ValueError("game error warmup must not exceed window")
        return self


class GameAttempt(BaseModel):
    """One native game, never one seat or one vector call. Inputs are private."""

    model_config = ConfigDict(extra="forbid")
    stream: int
    seed: int
    seat: int
    matchup: MatchConfig
    decks_digest: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    outcome: GameOutcome
    actions: list[int | str] = []
    interventions: list[Intervention] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    object_candidate_frames: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    error_class: str | None = None
    error: str | None = None
    frame_json: str | None = None
    native_trace: str | None = None
    observation: ObservationConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    scene_settings: DecisionSettings | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    unreadable_site: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decision_memory: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    discarded_samples: int = 0
    # A failed game's rows that an earlier update already learned from; only
    # exact-quota games span updates. A completed game's are in valid_samples.
    learned_samples: int = Field(default=0, exclude_if=lambda value: not value)
    valid_samples: int = 0
    seconds: float = 0

    @model_validator(mode="after")
    def failure_has_input_contract(self) -> "GameAttempt":
        if self.outcome == "resource_limit" and self.observation is None:
            raise ValueError("resource-limit replay requires observation configuration")
        if self.outcome == "unreadable" and (
            self.scene_settings is None or self.unreadable_site is None
        ):
            raise ValueError(
                "unreadable replay requires Scene settings and a failure site"
            )
        return self


class UnreadableAttempt(GameAttempt):
    """Collection evidence whose layout is serialized in the ledger context."""

    card_frames: bool = Field(exclude=True)


class GameErrorState(BaseModel):
    """Lifetime attempts plus the ordered rolling window of settled attempts.

    attempted = completed + crashed + abandoned. Abandoned attempts and their
    samples are counted apart from errors, discards and replacement debt.
    `replacement_debt` and `error_rate` are computed fields because run
    records serialize them.
    """

    attempted: int = 0
    completed: int = 0
    crashed: int = 0
    abandoned: int = 0
    abandoned_samples: int = 0
    discarded_samples: int = 0
    learned_samples: int = Field(default=0, exclude_if=lambda value: not value)
    replacement_samples: int = 0
    window: list[bool] = []
    # One-based settled game ordinals, excluding run interruptions.
    unreadable_recent: list[int] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    unreadable_counts: dict[str, int] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    by_cell: dict[str, dict[str, int]] = {}
    stop_reason: str | None = None

    @computed_field
    @property
    def replacement_debt(self) -> int:
        return self.discarded_samples - self.replacement_samples

    @computed_field
    @property
    def error_rate(self) -> float:
        return sum(self.window) / len(self.window) if self.window else 0.0


class GameErrorLimit(RuntimeError):
    """A retained rolling game error allowance has been exhausted."""


def settle(
    state: GameErrorState, attempt: GameAttempt, policy: GameErrorPolicy
) -> GameErrorState:
    """The state after `attempt` settles; `state` is unchanged."""
    match = attempt.matchup
    cell = ":".join(
        (
            managym.Deck(match.hero_deck, match.hero_sideboard).identity,
            managym.Deck(match.villain_deck, match.villain_sideboard).identity,
            str(attempt.seat),
        )
    )
    counts = dict(state.by_cell.get(cell, {}))
    counts[attempt.outcome] = counts.get(attempt.outcome, 0) + 1
    update: dict[str, object] = {
        "attempted": state.attempted + 1,
        "by_cell": {**state.by_cell, cell: counts},
    }
    if attempt.outcome in _RUN_INTERRUPTIONS:
        return state.model_copy(
            update=update
            | {
                "abandoned": state.abandoned + 1,
                "abandoned_samples": state.abandoned_samples
                + attempt.discarded_samples,
            }
        )
    failed = attempt.outcome != "completed"
    discarded = state.discarded_samples + attempt.discarded_samples
    # Valid samples repay the debt as it stands after this attempt's discards.
    repaid = min(discarded - state.replacement_samples, attempt.valid_samples)
    window = [*state.window, failed][-policy.window :]
    exceeded = (
        len(window) >= policy.warmup and sum(window) / len(window) > policy.threshold
    )
    settled = state.completed + state.crashed + 1
    recent = [
        index for index in state.unreadable_recent if index > settled - policy.window
    ]
    stop_reason = state.stop_reason
    if attempt.outcome == "unreadable":
        site = attempt.unreadable_site
        assert site is not None
        recent.append(settled)
        update["unreadable_counts"] = {
            **state.unreadable_counts,
            site: state.unreadable_counts.get(site, 0) + 1,
        }
        if (
            stop_reason is None
            and len(recent) / policy.window > policy.unreadable_threshold
        ):
            stop_reason = (
                f"unreadable_game_rate_exceeded ({len(recent)}/{policy.window} "
                f"> {policy.unreadable_threshold:g}): "
                f"{attempt.error or site}"
            )
    return state.model_copy(
        update=update
        | {
            "completed": state.completed + int(not failed),
            "crashed": state.crashed + int(failed),
            "discarded_samples": discarded,
            "learned_samples": state.learned_samples + attempt.learned_samples,
            "replacement_samples": state.replacement_samples + repaid,
            "window": window,
            "unreadable_recent": recent,
            "stop_reason": stop_reason
            or ("game_error_rate_exceeded" if exceeded else None),
        }
    )


@dataclass(frozen=True)
class GameErrorLedger:
    """One run attempt's append-only receipts, bound to its policy and build.

    These paths are private trusted training artifacts.
    """

    path: Path
    policy: GameErrorPolicy
    identities: Mapping[str, object]


# Persists one settled game and returns the state that counts it.
RecordAttempt = Callable[[GameErrorState, GameAttempt], GameErrorState]


def open_ledger(
    path: Path, policy: GameErrorPolicy, *, parents: Sequence[str] = ()
) -> tuple[GameErrorLedger, GameErrorState]:
    """Create this attempt's ledger; return it with the state `parents` settled.

    Parent ledgers stay immutable. A newline-terminated malformed line fails
    closed so no guessed counter can grant more allowance; an unterminated
    trailing partial line at EOF (such as from an ENOSPC/SIGKILL mid-write) is
    ignored as uncommitted. `path` must not exist.
    """
    state = GameErrorState()
    expected_policy = policy.model_dump(mode="json")
    for parent in parents:
        with Path(parent).open() as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        break
                    raise
                if entry["policy"] != expected_policy:
                    raise ValueError("game error ledger policy mismatch")
                state = settle(
                    state, GameAttempt.model_validate(entry["attempt"]), policy
                )
    ledger = GameErrorLedger(path, policy, runtime_identities().copy())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=False)
    return ledger, state


def append_attempt(
    ledger: GameErrorLedger,
    state: GameErrorState,
    attempt: GameAttempt,
    context: Mapping[str, object],
) -> GameErrorState:
    """Fsync `attempt`'s receipt, then return the state that counts it."""
    saved_context = dict(context)
    if isinstance(attempt, UnreadableAttempt):
        saved_context["scene_card_frames"] = attempt.card_frames
    entry: dict[str, object] = {
        "schema": 1,
        "policy": ledger.policy.model_dump(mode="json"),
        "attempt": attempt.model_dump(mode="json"),
        "context": saved_context,
    }
    if attempt.outcome != "completed":
        entry["identities"] = ledger.identities
    # Retain the original prefix before updating counters or resetting native
    # state. A crash after this fsync still counts on restart.
    with ledger.path.open("a") as stream:
        stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return settle(state, attempt, ledger.policy)


def replay_attempt(attempt: GameAttempt) -> dict[str, object]:
    """Replay retained choices and bind the final attempt to its original offer.

    AgentError and PyO3 panic are recorded here only around native gameplay.
    Process interrupts escape. Divergence before the retained failing action is
    distinct from reproducing the original failure.
    """
    env = managym.Env(
        seed=attempt.seed,
        skip_trivial=True,
        decision_memory=(
            attempt.decision_memory
            if attempt.decision_memory is not None
            else bool(
                attempt.observation and attempt.observation.max_decision_records > 0
            )
        ),
        decision_memory_include_own=bool(
            attempt.observation and attempt.observation.decision_memory_include_own
        ),
    )
    env.reset(Match(attempt.matchup).to_rust())
    frame: str | None = None
    agreement = ReplayAgreement(attempt.outcome)
    space = (
        ObservationSpace(attempt.observation)
        if attempt.outcome == "resource_limit" and attempt.observation is not None
        else None
    )
    # Replay the same fixed allocation at every step, as the collector does.
    boundaries = interventions_by_offset(attempt)
    if any(offset > len(attempt.actions) for offset in boundaries):
        raise ValueError("intervention outside retained action prefix")
    remaining_frames = set(attempt.object_candidate_frames)
    for index, action in enumerate(attempt.actions):
        apply_boundary(env, boundaries.get(index, ()), remaining_frames)
        if attempt.outcome != "unreadable" and index == len(attempt.actions) - 1:
            frame = env.semantic_decision_frame_json()
            if attempt.frame_json is not None:
                agreement.matches_binding = frame == attempt.frame_json
                if not agreement.matches_binding:
                    return {
                        **asdict(agreement),
                        "status": "binding_mismatch",
                        "action_index": index,
                        "frame": frame,
                    }
            agreement.at_retained_failure = True
        try:
            if isinstance(action, str):
                env.execute_semantic_command_json(action)
                observation = env.observation_for_player(env.current_agent_index() or 0)
                terminated, truncated = env.is_game_over(), False
            else:
                observation, _, terminated, truncated, _ = env.step(action)
        except BaseException as error:
            if (
                not isinstance(error, managym.AgentError)
                and type(error).__name__ != "PanicException"
            ):
                raise
            agreement.matches_error = matches_retained_error(
                error, attempt.error_class, attempt.error
            )
            return {
                **asdict(agreement),
                "status": "failed",
                "action_index": index,
                "frame": frame,
                "error_class": type(error).__name__,
                "error": str(error),
            }
        if space is not None:
            # Native gameplay alone cannot reproduce an allocation failure.
            try:
                encode_policy_batch(space, [observation])
            except managym.ObservationCapacity as error:
                retained = matches_retained_error(
                    error, attempt.error_class, attempt.error
                )
                agreement.matches_error = (
                    None
                    if retained is None
                    else agreement.at_retained_failure and retained
                )
                return {
                    **asdict(agreement),
                    "status": "failed",
                    "action_index": index,
                    "frame": frame,
                    "error_class": type(error).__name__,
                    "error": str(error),
                }
        if terminated or truncated:
            return {
                **asdict(agreement),
                "status": "completed" if terminated else "truncated",
                "action_index": index,
                "frame": frame,
            }
    apply_boundary(env, boundaries.get(len(attempt.actions), ()), remaining_frames)
    if remaining_frames:
        raise ValueError("snapshot object candidate frame missing")
    if attempt.outcome == "unreadable":
        settings = attempt.scene_settings
        assert settings is not None
        frame = env.semantic_decision_frame_json()
        agreement.matches_binding = frame == attempt.frame_json
        agreement.at_retained_failure = agreement.matches_binding
        if not agreement.matches_binding:
            return {**asdict(agreement), "status": "binding_mismatch", "frame": frame}
        try:
            card_frames = isinstance(attempt, UnreadableAttempt) and attempt.card_frames
            SceneSpace(settings, card_frames=card_frames).decision_rows(
                env, env.observation_for_player(attempt.seat)
            )
        except managym.AgentError as error:
            agreement.matches_error = matches_retained_error(
                error, attempt.error_class, attempt.error
            )
            return {
                **asdict(agreement),
                "status": "failed",
                "frame": frame,
                "error_class": type(error).__name__,
                "error": str(error),
            }
    return {
        **asdict(agreement),
        "status": "advanced",
        "actions": len(attempt.actions),
        "frame": frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument(
        "--attempt", type=int, required=True, help="One-based receipt line"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=30,
        help="Replay time limit in seconds (default %(default)s)",
    )
    parser.add_argument("--allow-changed-runtime", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attempt < 1 or not 0 < args.seconds <= 300:
        parser.error("attempt must be positive and seconds in (0, 300]")
    if not args.worker:
        run_bounded_replay("manabot.training.state.game_errors", args.seconds)
    try:
        with args.ledger.open() as stream:
            line = next(islice(stream, args.attempt - 1, args.attempt), None)
    except FileNotFoundError:
        parser.error(f"ledger file not found at {args.ledger}")
    if line is None:
        parser.error("attempt is beyond the end of the ledger")
    entry = json.loads(line)
    if entry.get("schema") in {
        "managym-game-v1",
        "native-failure-v1",
        "training-game-checkpoint-v1",
    }:
        receipt = read_record(args.ledger)
        identities = receipt.identities
    else:
        raw = entry["attempt"]
        if isinstance(raw, dict) and raw.get("outcome") == "unreadable":
            context = entry.get("context", {})
            if not isinstance(context, dict):
                parser.error("recorded attempt context must be an object")
            card_frames = context.get("scene_card_frames", False)
            if not isinstance(card_frames, bool):
                parser.error("recorded scene_card_frames must be a boolean")
            receipt = UnreadableAttempt(**raw, card_frames=card_frames)
        else:
            receipt = GameAttempt.model_validate(raw)
        if receipt.outcome == "completed":
            parser.error("select a failed attempt")
        identities = entry.get("identities")
        if identities is not None and not isinstance(identities, dict):
            parser.error("recorded runtime identities must be an object")
    check = check_replay_runtime(identities, require_source=True)
    if check.reason is not None and not args.allow_changed_runtime:
        parser.error(check.reason)
    if isinstance(receipt, GameAttempt):
        start = time.perf_counter()
        result = replay_attempt(receipt)
        result["seconds"] = time.perf_counter() - start
    else:
        result = {
            "status": "replayed",
            "results": replay_failure_inputs(receipt),
            "original_outcome": receipt.execution_outcome,
        }
    result.update(native_sha256=check.native_sha256, matches_runtime=check.matches)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
