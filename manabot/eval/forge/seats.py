"""Admit a policy once and seat it on native decisions in either referee."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import inf
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from manabot.env.match import Match
from manabot.eval.agent_loader import EvalTarget, resolve_eval_precision, select_device
from manabot.eval.agents import Sampler, local_checkpoint_ref, policy_cache
from manabot.eval.forge.protocol import GameRequest
from manabot.eval.forge.translate import Choose, PositionLoss
from manabot.infra.config import MatchConfig, ModelConfig
from manabot.policy.checkpoint import read_metadata
from manabot.policy.game_input import (
    decision_settings,
    game_input,
    rollout_format,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
from manabot.sim.search.decision_bucket import classify_decision
from manabot.sim.search.flat_mirror import ROOT_FLOOR, SearchChoice
from managym import (
    WORLD_SETUP,
    Env,
    GameSetup,
    Heuristic,
    Observation,
    PlayerConfig,
)
from managym.decision import DecisionFrame
from managym.disclosure import DecklistDisclosure
from managym.search import SearchError, restrict_prior

if TYPE_CHECKING:
    from manabot.eval.search_benchmark import SearchArm

SEARCH_SECONDS = 25.0


class NativeChoice(Protocol):
    def __call__(
        self,
        env: Env,
        observation: Observation,
        seed: int,
        /,
        *,
        deadline: float = inf,
        loss: PositionLoss | None = None,
    ) -> int: ...


@dataclass
class SearchMetrics:
    latency: list[float] = field(default_factory=list)
    skipped_reasons: Counter[str] = field(default_factory=Counter)
    commands: int = 0
    root_branches: int = 0
    truncated_decisions: int = 0

    def record(self, choice: SearchChoice, seconds: float) -> None:
        self.latency.append(seconds)
        if choice.skipped:
            self.skipped_reasons[choice.reason] += 1
        else:
            self.commands += choice.commands
            self.root_branches += choice.root_branches
            self.truncated_decisions += choice.truncated_decisions

    def receipt(self) -> dict:
        latency = self.latency
        median, p95 = (
            np.percentile(latency, [50, 95]).tolist() if latency else (None, None)
        )
        skipped = self.skipped_reasons.total()
        return {
            "decisions": len(latency),
            "searched": len(latency) - skipped,
            "skipped": skipped,
            "skipped_reasons": {
                "floor-skip": 0,
                "gate-skip": 0,
                "opaque-stack": 0,
                "truncated-continuation": 0,
                **self.skipped_reasons,
            },
            "commands": self.commands,
            "root_branches": self.root_branches,
            "truncated_decisions": self.truncated_decisions,
            "latency_seconds": {
                "mean": sum(latency) / len(latency) if latency else None,
                "median": median,
                "p95": p95,
            },
        }


def heuristic_seat() -> Choose:
    # One heuristic per game. In particular, its combat plan spans every
    # one-creature step that translates to a single Forge declaration.
    heuristic = Heuristic()

    def choose(_env: Env, observation: Observation) -> int:
        return heuristic.select_action(observation)

    return choose


@dataclass(frozen=True)
class EvaluationSeat:
    decklists: DecklistDisclosure = "closed"
    sampler: Sampler | None = None
    device: EvalTarget | None = None
    search: SearchArm | None = None

    def open_game(self, *, metrics: SearchMetrics | None = None) -> NativeChoice:
        sampler = self.sampler
        if self.search is not None:
            assert sampler is not None
            return _search_choice(sampler, self.search, metrics=metrics)
        heuristic = heuristic_seat() if sampler is None else None

        def choose(
            env: Env,
            observation: Observation,
            seed: int,
            *,
            deadline: float = inf,
            loss: PositionLoss | None = None,
        ) -> int:
            if sampler is not None:
                return sampler.choose_native(env, observation, seed)
            assert heuristic is not None
            return heuristic(env, observation)

        return choose

    def warm(self, request: GameRequest, *, control: bool) -> None:
        sampler = self.sampler
        if sampler is None:
            return
        env = self.env(request.seed % 2**64)
        obs, _ = env.reset(self.setup(request, control=control))
        if self.search is None:
            sampler.choose_native(env, obs, 0)
            return
        from manabot.eval.search_benchmark import predict_root

        predict_root(
            sampler.policy.active,
            rollout_format(sampler.space),
            obs,
            decision_settings(sampler.space).action_overflow,
            env=env,
        )

    def env(self, seed: int) -> Env:
        if self.sampler is None:
            return Env(seed)
        inputs = game_input(self.sampler.space, seat_mana=True)
        return Env(
            seed,
            decision_memory=inputs.decision_memory,
            decision_memory_include_own=inputs.decision_memory_include_own,
        )

    def setup(self, request: GameRequest, *, control: bool) -> GameSetup:
        sampler = self.sampler
        world = (
            WORLD_SETUP
            if sampler and "world_digest" in sampler.policy.inputs.world_binding
            else None
        )
        first, second = (
            PlayerConfig(str(i), {card.name: card.count for card in deck}, world=world)
            for i, deck in enumerate(request.decks)
        )
        settings = decision_settings(sampler.space) if sampler else None
        candidate = settings.mana_payment if settings else "auto"
        floats = settings.mana_floats if settings else "off"
        opponent = "manual" if control else "auto"
        config = MatchConfig.from_players(
            first,
            second,
            decklists=self.decklists,
            mana_payment=(candidate, opponent)
            if request.seat == 0
            else (opponent, candidate),
            mana_floats=(floats, "off") if request.seat == 0 else ("off", floats),
        )
        if sampler:
            sampler.admit(config)
        return Match(config).to_rust()

    def receipt(self) -> dict:
        sampler = self.sampler
        settings = decision_settings(sampler.space) if sampler else None
        return {
            "decklists": self.decklists,
            "mana_payment": settings.mana_payment if settings else "auto",
            "mana_floats": settings.mana_floats if settings else "off",
            "heuristic_version": None if sampler else HEURISTIC_VERSION,
            "checkpoint_sha256": sampler.policy.inputs.sha256 if sampler else None,
            "device": self.device,
            "precision": sampler.policy.key[1] if sampler else None,
            "compiled": sampler.policy.execution.compiled if sampler else None,
            "search_arm": self.search.model_dump(mode="json") if self.search else None,
            "sampling": ("deterministic" if sampler.deterministic else "seeded-pcg64")
            if sampler
            else None,
        }


def checkpoint_seat(
    path: Path,
    *,
    deterministic: bool,
    decklists: DecklistDisclosure,
    precision: EvalPrecision | Literal["auto"] = "auto",
    search: SearchArm | None = None,
) -> EvaluationSeat:
    ref = local_checkpoint_ref(path)
    device = select_device(checkpoints=(ref.path,))
    if precision == "auto":
        metadata = read_metadata(ref.path)
        precision = (
            "float32"
            if metadata.get("policy_input") == "scene"
            else resolve_eval_precision(
                device, ModelConfig.from_checkpoint(metadata["hypers"]["agent_hypers"])
            )
        )
    policy = policy_cache(device, capacity=1, compiled=False).forward(ref, precision)
    if search is not None:
        if not policy.active.supports_search:
            raise ValueError(
                "search requires a signed-outcome checkpoint without belief inputs"
            )
    sampler = Sampler(
        ref.key, policy, deterministic=deterministic, allow_deck_repetition=True
    )
    return EvaluationSeat(decklists, sampler, device, search)


def _search_choice(
    sampler: Sampler,
    arm: SearchArm,
    *,
    metrics: SearchMetrics | None,
) -> NativeChoice:
    # Keep Etude scheduling and training imports off raw play and CLI help.
    from manabot.eval.search_benchmark import (
        SearchDeadline,
        check_deadline,
        decision_context,
        flat_mirror_choice,
        predict_root,
    )

    evaluator = sampler.policy.active
    settings = decision_settings(sampler.space)
    layout = rollout_format(sampler.space)
    overflow = settings.action_overflow
    threads = arm.positive_int("threads", 1)

    def choose(
        env: Env,
        obs: Observation,
        seed: int,
        *,
        deadline: float = inf,
        loss: PositionLoss | None = None,
    ) -> int:
        started = perf_counter()
        choice = at_root(env, obs, seed, min(deadline, started + SEARCH_SECONDS), loss)
        if metrics is not None:
            metrics.record(choice, perf_counter() - started)
        return choice.action

    def at_root(
        env: Env,
        obs: Observation,
        seed: int,
        deadline: float,
        loss: PositionLoss | None,
    ) -> SearchChoice:
        actions = obs.action_space.actions
        if len(actions) > settings.max_actions:
            return SearchChoice(
                sampler.choose_native(env, obs, seed), "action-overflow", skipped=True
            )
        prior, _ = predict_root(evaluator, layout, obs, overflow, env=env)

        def skip(reason: str) -> SearchChoice:
            slot = sampler.sample(np.log(prior), np.ones(len(prior), dtype=bool), seed)
            return SearchChoice(slot, reason, skipped=True)

        if loss is not None:
            if loss.truncated:
                return skip("truncated-continuation")
            if loss.opaque_stack_ids:
                return skip("opaque-stack")
        try:
            check_deadline(deadline)
            frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
            _, retained = restrict_prior(prior, ROOT_FLOOR)
            bucket = classify_decision(
                obs, retained_offers=len(retained), max_prior=float(prior.max())
            )
            context = decision_context(
                env,
                frame,
                evaluator,
                layout,
                prior,
                seed,
                deadline,
                overflow,
                threads,
                bucket,
            )
            choice = flat_mirror_choice(context, arm)
            check_deadline(deadline)
        except SearchDeadline:
            return skip("search-timeout")
        except SearchError as error:
            return skip(f"search-unavailable:{error.reason}")
        return choice

    return choose
